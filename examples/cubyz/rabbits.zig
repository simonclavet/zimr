//! rabbits.zig - Procedural rabbits, fuzzy looping runs, in-place ground-pile snares,
//! and unattended per-rabbit accumulated hazard catching (`src/notes/rabbit_work_plan.md`).
//!
//! Design summary (all 7 decisions locked with Simon, Dec 25-26 2026):
//! - Deterministic macro-cell territories (`240 m x 240 m`) hashed from `world_seed` with
//!   elevation-graded rarity (valleys ~45%, foothills ~20%, alpine ~4% snowshoe hare).
//! - One rabbit per closed looping path (`75-120 m` perimeter); zero simulation when all
//!   players are farther than `96 m` (`active_sim_radius_m`).
//! - When loaded, the rabbit spends ~75% of calm time running back and forth on its favorite
//!   loop (wearing in readable, intentionally fuzzy traces) and ~25% wandering randomly off
//!   the loop to graze, bolting faster than player sprint (`9.8 m/s`) when approached.
//! - In-place crafting only (no pre-crafted snare items): piling `2 twigs + 1 bark cord`
//!   within `0.75 m` on natural ground enables `[RMB] Make Snare` anywhere (`0%` catch if
//!   not within `3.0 m` of an active loop).
//! - Unattended catches accumulate continuous per-rabbit hazard at `30%` per 20-min day
//!   (`1200 s`) for 1 snare, with diminishing path weights `[1.00, 0.70, 0.40, 0.10, 0.00]`
//!   and a proximity surprise penalty below `25 m` (`0%` extra at `<= 4 m`).
//! - Permanent removal on catch (no respawn for now); harvesting consumes all snare parts
//!   and spawns a physical `raw_rabbit` `Thing`, while dismantling an unused armed snare
//!   consumes `bark_cord` and drops `2 twigs` loose.
//! - Zero mutable globals and zero GPU/C dependencies: compiles into host tests, server,
//!   native Vulkan, and WebGPU alike.

const std = @import("std");
const zm = @import("zm");

const physics = @import("physics.zig");
const terrain = @import("terrain.zig");
const things = @import("things.zig");
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;
const Crc32 = std.hash.Crc32;
const Quat = zm.Quat;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const atan2Rad = zm.atan2Rad;
const clamp = zm.clamp;
const cosRad = zm.cosRad;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const floori = zm.floori;
const pi = zm.pi;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const readInt = std.mem.readInt;
const sinRad = zm.sinRad;
const testing_allocator = std.testing.allocator;
const writeInt = std.mem.writeInt;

pub const ThingId = things.ThingId;
pub const ThingKind = things.ThingKind;
pub const ThingStore = things.ThingStore;
pub const TerrainGenerator = terrain.TerrainGenerator;

/// Bijection packing macro-cell `(cell_x, cell_y)` into a unique `u32` (`0` = invalid/none).
pub const RabbitId = u32;
pub const invalid_rabbit_id: RabbitId = 0;

/// Macro-cell grid spacing in meters (`240 m x 240 m` per candidate territory cell).
pub const cell_size_m: f64 = 240.0;
/// Closed loop waypoint count per territory.
pub const waypoint_count: usize = 20;
/// Number of denser "pinch-point" sign clusters along each loop (pellets + chewed twigs + fur tuft).
pub const pinch_point_count: usize = 3;

/// Active live simulation radius around players; territories farther away do zero per-frame simulation.
pub const active_sim_radius_m: f64 = 96.0;
/// Maximum distance from a player at which an armed snare is spooked (hazard pauses while player camps nearby).
pub const spook_snare_radius_m: f64 = 28.0;
/// Maximum distance from a rabbit loop for a snare to pair with that rabbit path.
pub const snare_pair_radius_m: f64 = 3.0;
/// Minimum spacing allowed between two snares when crafting (`Make Snare` refused closer than this).
pub const snare_min_build_spacing_m: f64 = 1.5;

/// Ground-pile cluster matching bounds (`2 twigs + 1 bark cord`, Locked D1).
pub const pile_radius_xy_m: f64 = 0.75;
pub const pile_height_z_m: f64 = 0.45;
/// Deliberate `[RMB]` hold duration to tie a snare in place (`~3.5 s`, Locked D1/D5).
pub const make_snare_hold_s: f32 = 3.5;

/// Base catch tuning (Locked D3 & D5): 30% catch chance in 1 in-game day (`20 real min = 1200 s`).
pub const day_duration_s: f64 = 1200.0;
pub const base_daily_catch_prob: f64 = 0.30;
/// `-ln(1 - 0.30) / 1200.0` = `0.35667494393873245 / 1200.0` per second.
pub const base_hazard_per_s: f64 = -@log(1.0 - base_daily_catch_prob) / day_duration_s;

/// Diminishing per-path weights (Locked D5): rabbit grows warier on its single loop after 2-3 snares.
pub const path_snare_weights = [_]f64{ 1.00, 0.70, 0.40, 0.10 };
/// Proximity surprise penalty ramp (Locked D5): `0%` extra at `<= 4 m`, `100%` full surprise at `>= 25 m`.
pub const surprise_min_spacing_m: f64 = 4.0;
pub const surprise_full_spacing_m: f64 = 25.0;

/// Live rabbit speeds & awareness radii (flee speed strictly faster than player sprint).
pub const loop_hop_speed_mps: f32 = 2.1;
pub const wander_hop_speed_mps: f32 = 1.75;
pub const return_hop_speed_mps: f32 = 3.2;
pub const flee_speed_mps: f32 = 9.8;
pub const alert_radius_m: f64 = 28.0;
pub const flee_radius_upright_m: f64 = 22.0;
pub const flee_radius_crouched_m: f64 = 14.0;
pub const flee_radius_sprinting_m: f64 = 28.0;
pub const flee_safe_distance_m: f64 = 42.0;
pub const min_flee_run_m: f64 = 35.0;
pub const return_clear_distance_m: f64 = 32.0;
/// Live catch distance when a roaming rabbit physically crosses an armed snare whose hazard is due.
pub const live_catch_radius_m: f64 = 0.85;

/// Elevation-graded rarity chances per suitable `240 m x 240 m` macro-cell (Locked D6).
pub const valley_spawn_chance: f64 = 0.45;
pub const foothill_spawn_chance: f64 = 0.20;
pub const alpine_spawn_chance: f64 = 0.04;

/// How long old traces remain faintly visible after a rabbit is caught before fading out completely.
pub const depleted_trace_fade_s: f64 = day_duration_s;

/// `rabbits.bin` archive format (`"OFTR"`, version 1, trailing CRC32).
pub const archive_magic = [4]u8{ 'O', 'F', 'T', 'R' };
pub const archive_version: u32 = 1;
const archive_header_bytes: usize = 28;
const rabbit_record_bytes: usize = 28;
const snare_record_bytes: usize = 48;
const archive_trailer_bytes: usize = 4;
const max_archive_records: u32 = 65_536;

pub const ArchiveError = error{
    CorruptRabbitsArchive,
    UnsupportedRabbitsVersion,
    OutOfMemory,
};

/// Minimal player observation needed for rabbit spook & snare unattended checks.
pub const PlayerPresence = struct {
    pos: [3]f64,
    is_crouched: bool = false,
    is_sprinting: bool = false,
};

/// Lifecycle status of a territory's single rabbit (persisted in `rabbits.bin`).
pub const RabbitStatus = enum(u8) {
    alive = 0,
    caught = 1,
    removed = 2,
};

/// Runtime behavioral mode of a live loaded rabbit (transient, not persisted).
pub const RabbitMode = enum(u8) {
    runway_loop = 0,
    graze_wander = 1,
    alert = 2,
    fleeing = 3,
    hiding = 4,
    returning = 5,
};

/// State of an anchored snare placed in the world (Locked D3: bent = armed, upright = caught).
pub const SnareState = enum(u8) {
    armed = 0,
    caught = 1,
};

/// Elevation band used to grade rabbit path rarity across valleys, foothills, and high mountains.
pub const ElevationBand = enum(u8) {
    valley = 0,
    foothill = 1,
    alpine = 2,
};

/// Sampled world point and unit horizontal tangent along a closed rabbit loop.
pub const LoopSample = struct {
    pos: [3]f64,
    tangent_xy: [2]f32,
};

/// Closest point projection onto a closed rabbit loop polyline.
pub const LoopHit = struct {
    dist_xy_m: f64,
    loop_dist_m: f32,
    pos: [3]f64,
    tangent_yaw: f32,
};

const SurfaceSample = struct {
    col: terrain.ColumnSample,
    z_m: f64,
};

/// Effective unattended hazard multiplier and contributing armed snare count for one rabbit.
pub const HazardSummary = struct {
    total_mult: f64,
    count: usize,
};

const ThreatInfo = struct {
    dist_m: f64,
    player: PlayerPresence,
};

/// Deterministic procedural rabbit territory regenerated on demand from `(world_seed, cell_x, cell_y)`.
pub const RabbitTerritory = struct {
    id: RabbitId,
    cell_x: i32,
    cell_y: i32,
    band: ElevationBand,
    is_snow_coat: bool,
    anchor: [3]f64,
    waypoints: [waypoint_count][3]f64,
    /// Cumulative arc length from waypoint 0 through `waypoint_count` (closing back to waypoint 0).
    cum_dist_m: [waypoint_count + 1]f32,
    perimeter_m: f32,
    /// Indices of 3 denser sign "pinch points" along the loop (chewed pale twigs + fur tuft + pellets).
    pinch_points: [pinch_point_count]u8,
    bounds_min_xy: [2]f64,
    bounds_max_xy: [2]f64,

    /// Sample a world position and unit horizontal tangent along the closed loop at distance `dist_m`.
    pub fn sampleLoop(self: *const RabbitTerritory, dist_m: f32) LoopSample {
        const peri: f32 = @max(self.perimeter_m, 1.0);
        var s: f32 = @mod(dist_m, peri);
        if (s < 0.0) {
            s += peri;
        }
        var seg: usize = 0;
        while (seg + 1 < waypoint_count and self.cum_dist_m[seg + 1] <= s) : (seg += 1) {}
        const next_idx: usize = (seg + 1) % waypoint_count;
        const seg_start: f32 = self.cum_dist_m[seg];
        const seg_len: f32 = @max(self.cum_dist_m[seg + 1] - seg_start, 0.001);
        const t: f64 = clamp(_f64((s - seg_start) / seg_len), 0.0, 1.0);
        const a: [3]f64 = self.waypoints[seg];
        const b: [3]f64 = self.waypoints[next_idx];
        const dx: f32 = _f32(b[0] - a[0]);
        const dy: f32 = _f32(b[1] - a[1]);
        const len_xy: f32 = @sqrt(dx * dx + dy * dy);
        const inv_xy: f32 = if (len_xy > 1e-4) 1.0 / len_xy else 0.0;
        return .{
            .pos = .{
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            },
            .tangent_xy = .{ dx * inv_xy, dy * inv_xy },
        };
    }

    /// Nearest point along the loop polyline to horizontal point `(x, y)`.
    pub fn closestPointOnLoop(
        self: *const RabbitTerritory,
        x: f64,
        y: f64,
    ) LoopHit {
        var best_sq: f64 = 1e18;
        var best_pos: [3]f64 = self.waypoints[0];
        var best_s: f32 = 0.0;
        var best_yaw: f32 = 0.0;
        for (0..waypoint_count) |i| {
            const j: usize = (i + 1) % waypoint_count;
            const a: [3]f64 = self.waypoints[i];
            const b: [3]f64 = self.waypoints[j];
            const abx: f64 = b[0] - a[0];
            const aby: f64 = b[1] - a[1];
            const ab_sq: f64 = abx * abx + aby * aby;
            const t_raw: f64 = if (ab_sq > 1e-6) ((x - a[0]) * abx + (y - a[1]) * aby) / ab_sq else 0.0;
            const t: f64 = clamp(t_raw, 0.0, 1.0);
            const px: f64 = a[0] + abx * t;
            const py: f64 = a[1] + aby * t;
            const dx: f64 = x - px;
            const dy: f64 = y - py;
            const d_sq: f64 = dx * dx + dy * dy;
            if (d_sq < best_sq) {
                best_sq = d_sq;
                best_pos = .{ px, py, a[2] + (b[2] - a[2]) * t };
                best_s = self.cum_dist_m[i] + (self.cum_dist_m[i + 1] - self.cum_dist_m[i]) * _f32(t);
                best_yaw = atan2Rad(_f32(aby), _f32(abx));
            }
        }
        return .{
            .dist_xy_m = @sqrt(best_sq),
            .loop_dist_m = best_s,
            .pos = best_pos,
            .tangent_yaw = best_yaw,
        };
    }
};

/// Result of finding the nearest rabbit territory loop around a world coordinate.
pub const NearestLoopHit = struct {
    rabbit_id: RabbitId,
    dist_xy_m: f64,
    loop_dist_m: f32,
    tangent_yaw: f32,
};

/// Persistent dynamic state of one territory's rabbit (`rabbits.bin`).
pub const RabbitRecord = struct {
    id: RabbitId,
    status: RabbitStatus = .alive,
    accumulated_hazard: f64 = 0.0,
    caught_world_sec: f64 = 0.0,
    caught_by_snare: ThingId = things.invalid_id,
};

/// Transient live simulation state for a rabbit within `active_sim_radius_m` of a player.
pub const LiveRabbit = struct {
    territory_id: RabbitId,
    mode: RabbitMode = .runway_loop,
    pos: [3]f64,
    yaw_rad: f32 = 0.0,
    /// `0..1` hop arc phase while moving.
    hop_phase: f32 = 0.0,
    /// `0` = upright listening ears, `1` = ears laid sleekly back while bolting.
    ear_fold: f32 = 0.0,
    loop_dist_m: f32 = 0.0,
    /// `+1` forward or `-1` reverse along the closed loop.
    loop_dir: i8 = 1,
    /// Countdown timer for grazing pauses, alert freezes, or hiding in cover.
    mode_timer_s: f32 = 0.0,
    /// Distance remaining before considering a direction flip or brief off-loop grazing excursion.
    next_decision_dist_m: f32 = 18.0,
    /// Current off-loop grazing target or flee target.
    target_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    /// World point where a flee burst began (to enforce `min_flee_run_m`).
    flee_origin: [3]f64 = .{ 0.0, 0.0, 0.0 },
    /// Deterministic PRNG state for natural pauses, reversals, and random off-loop grazing.
    rng_state: u64 = 1,
    /// Whether this rabbit was touched during the current active frame.
    seen_this_step: bool = false,
};

/// Persistent record of an anchored snare placed in the world (`rabbits.bin`), linked to a `.fast` `ThingId`.
pub const SnareRecord = struct {
    thing_id: ThingId,
    world_pos: [3]f64,
    facing_yaw: f32,
    paired_rabbit_id: RabbitId,
    built_order: u32,
    state: SnareState = .armed,
};

/// Result of matching a ground pile of `2 twigs + 1 bark cord` around an aimed loose `Thing` (Locked D1 & D2).
pub const MakeSnarePile = struct {
    twig_ids: [2]ThingId,
    cord_id: ThingId,
    center_pos: [3]f64,
    facing_yaw: f32,
    paired_rabbit_id: RabbitId,
};

/// Result of dismantling an unused armed snare (Locked D7: cord lost, 2 twigs dropped loose).
pub const DismantleResult = struct {
    twig_ids: [2]ThingId,
};

/// Result of stepping the rabbit ecology & snare hazard system for one tick.
pub const StepEvents = struct {
    new_catches: u32 = 0,
    live_catches: u32 = 0,
    rabbits_bolted: u32 = 0,
};

/// Deterministic SplitMix64 hash mixer (zero mutable globals).
fn mix64(seed_in: u64) u64 {
    var z: u64 = seed_in +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

/// Deterministic hash of `(world_seed, a, b, salt)` -> `u64`.
fn hashCell(world_seed: u64, a: i32, b: i32, salt: u64) u64 {
    const ua: u64 = @as(u32, @bitCast(a));
    const ub: u64 = @as(u32, @bitCast(b));
    return mix64(world_seed ^ (ua *% 0xD6E8_FEB8_6659_FD93) ^ (ub *% 0xA5A3_564E_27F8_862D) ^ salt);
}

/// Uniform deterministic float in `[0, 1)`.
fn unitFromU64(h: u64) f64 {
    const mantissa: u64 = h >> 11;
    return _f64(mantissa) * (1.0 / 9007199254740992.0);
}

/// Uniform strictly-positive float in `(0, 1]` suitable for `-ln(u)`.
fn positiveUnitFromU64(h: u64) f64 {
    const mantissa: u64 = (h >> 11) | 1;
    return _f64(mantissa) / 9007199254740992.0;
}

/// Pack macro-cell coordinates `(-32767..32767)` bijectively into a non-zero `RabbitId`.
pub fn rabbitIdForCell(cell_x: i32, cell_y: i32) RabbitId {
    if (cell_x < -32767 or cell_x > 32767 or cell_y < -32767 or cell_y > 32767) {
        return invalid_rabbit_id;
    }
    const ux: u32 = @intCast(cell_x + 32768);
    const uy: u32 = @intCast(cell_y + 32768);
    return (ux << 16) | uy;
}

/// Unpack a valid `RabbitId` back into its macro-cell coordinates `(cell_x, cell_y)`.
pub fn cellForRabbitId(id: RabbitId) ?[2]i32 {
    if (id == invalid_rabbit_id) {
        return null;
    }
    const ux: i32 = @intCast(id >> 16);
    const uy: i32 = @intCast(id & 0xFFFF);
    if (ux == 0 or uy == 0) {
        return null;
    }
    return .{ ux - 32768, uy - 32768 };
}

/// Macro-cell coordinate containing world position `(x_m, y_m)`.
pub fn cellForWorldPos(x_m: f64, y_m: f64) [2]i32 {
    return .{
        floori(i32, x_m / cell_size_m),
        floori(i32, y_m / cell_size_m),
    };
}

/// Deterministic unit exponential catch threshold `-ln(u)` for a given `(world_seed, rabbit_id)`.
pub fn catchThresholdForRabbit(world_seed: u64, rabbit_id: RabbitId) f64 {
    const h: u64 = mix64(world_seed ^ (@as(u64, rabbit_id) *% 0x94D0_49BB_1331_11EB) ^ 0x5241_4242_4954_5331);
    return -@log(positiveUnitFromU64(h));
}

/// Proximity surprise factor (Locked D5): `0` at `<= 4 m`, ramps linearly to `1` at `>= 25 m`.
pub fn proximitySurpriseFactor(min_dist_m: f64) f64 {
    if (min_dist_m <= surprise_min_spacing_m) {
        return 0.0;
    }
    if (min_dist_m >= surprise_full_spacing_m) {
        return 1.0;
    }
    return (min_dist_m - surprise_min_spacing_m) / (surprise_full_spacing_m - surprise_min_spacing_m);
}

/// Diminishing per-path weight for the `rank`-th armed snare on a loop (`0`-based, Locked D5).
pub fn pathRankWeight(rank: usize) f64 {
    if (rank < path_snare_weights.len) {
        return path_snare_weights[rank];
    }
    return 0.0;
}

/// Classify a dry terrain column into valley / foothill / alpine rarity band (Locked D6).
pub fn classifyElevationBand(col: terrain.ColumnSample) ?ElevationBand {
    if (col.isWet()) {
        return null;
    }
    switch (col.biome.kind) {
        .ocean, .beach, .desert => return null,
        .alpine_peaks => return .alpine,
        .snow_tundra, .forest, .plains => {},
    }
    const surface_m: f32 = _f32(col.surface_height) * voxel.block_m;
    if (surface_m >= 42.0 or col.climate.mountainness >= 0.68) {
        return .alpine;
    }
    if (surface_m >= 24.0 or col.climate.mountainness >= 0.45 or col.biome.kind == .snow_tundra) {
        return .foothill;
    }
    return .valley;
}

/// Spawn probability for a suitable macro-cell in `band` (Locked D6).
pub fn spawnChanceForBand(band: ElevationBand) f64 {
    return switch (band) {
        .valley => valley_spawn_chance,
        .foothill => foothill_spawn_chance,
        .alpine => alpine_spawn_chance,
    };
}

fn distSq2(ax: f64, ay: f64, bx: f64, by: f64) f64 {
    const dx: f64 = ax - bx;
    const dy: f64 = ay - by;
    return dx * dx + dy * dy;
}

fn minPlayerDistSqXY(pos: [3]f64, players: []const PlayerPresence) f64 {
    if (players.len == 0) {
        return 1e18;
    }
    var best: f64 = distSq2(pos[0], pos[1], players[0].pos[0], players[0].pos[1]);
    for (players[1..]) |p| {
        const d: f64 = distSq2(pos[0], pos[1], p.pos[0], p.pos[1]);
        if (d < best) {
            best = d;
        }
    }
    return best;
}

fn sampleSurfaceZ(
    gen: *const TerrainGenerator,
    x_m: f64,
    y_m: f64,
) SurfaceSample {
    const bx: i32 = @floor(x_m * _f64(voxel.blocks_per_m));
    const by: i32 = @floor(y_m * _f64(voxel.blocks_per_m));
    const col: terrain.ColumnSample = gen.sampleColumn(bx, by);
    return .{
        .col = col,
        .z_m = _f64(col.surface_height + 1) * _f64(voxel.block_m),
    };
}

/// Deterministically generate the single rabbit territory for macro-cell `(cell_x, cell_y)`, or `null`
/// if the cell rolls inactive or has no suitable dry, gently sloped woodland/meadow ground.
pub fn generateTerritory(
    gen: *const TerrainGenerator,
    cell_x: i32,
    cell_y: i32,
) ?RabbitTerritory {
    const rabbit_id: RabbitId = rabbitIdForCell(cell_x, cell_y);
    if (rabbit_id == invalid_rabbit_id) {
        return null;
    }
    const seed: u64 = gen.world_seed;
    const origin_x: f64 = _f64(cell_x) * cell_size_m;
    const origin_y: f64 = _f64(cell_y) * cell_size_m;

    // Sample up to 6 deterministic anchor candidates well inside the cell to find a dry, gentle spot.
    var best_anchor_x: f64 = 0.0;
    var best_anchor_y: f64 = 0.0;
    var best_anchor_z: f64 = 0.0;
    var best_band: ?ElevationBand = null;
    var best_snow: bool = false;
    var best_score: f64 = -1e9;

    for (0..6) |cand_idx| {
        const salt: u64 = 0x100 + @as(u64, cand_idx) * 17;
        const hx: u64 = hashCell(seed, cell_x, cell_y, salt);
        const hy: u64 = hashCell(seed, cell_x, cell_y, salt + 1);
        const cx: f64 = origin_x + 48.0 + unitFromU64(hx) * (cell_size_m - 96.0);
        const cy: f64 = origin_y + 48.0 + unitFromU64(hy) * (cell_size_m - 96.0);
        const s: SurfaceSample = sampleSurfaceZ(gen, cx, cy);
        const band: ElevationBand = classifyElevationBand(s.col) orelse continue;

        // Check local slope around anchor so we never anchor on a cliff face.
        const n_z: f64 = sampleSurfaceZ(gen, cx, cy + 4.0).z_m;
        const e_z: f64 = sampleSurfaceZ(gen, cx + 4.0, cy).z_m;
        const local_slope: f64 = @max(@abs(n_z - s.z_m), @abs(e_z - s.z_m));
        if (local_slope > 2.2) {
            continue;
        }
        // Favor forest/meadow edges (vegetation around 0.50) and gentler ground.
        const veg_fit: f64 = 1.0 - @abs(_f64(s.col.climate.vegetation) - 0.52);
        const score: f64 = veg_fit * 2.0 - local_slope * 0.5;
        if (score > best_score) {
            best_score = score;
            best_anchor_x = cx;
            best_anchor_y = cy;
            best_anchor_z = s.z_m;
            best_band = band;
            best_snow = s.col.biome.kind == .snow_tundra or
                s.col.biome.kind == .alpine_peaks or
                s.col.biome.top_block_type == gen.blocks.snow;
        }
    }

    const band: ElevationBand = best_band orelse return null;
    const spawn_roll: f64 = unitFromU64(hashCell(seed, cell_x, cell_y, 0x7777));
    if (spawn_roll >= spawnChanceForBand(band)) {
        return null;
    }

    // Build an organic closed loop (`75-120 m` perimeter) around the chosen anchor.
    const r_base: f64 = 13.0 + unitFromU64(hashCell(seed, cell_x, cell_y, 0x200)) * 6.0;
    const phase1: f64 = unitFromU64(hashCell(seed, cell_x, cell_y, 0x201)) * 2.0 * _f64(pi);
    const phase2: f64 = unitFromU64(hashCell(seed, cell_x, cell_y, 0x202)) * 2.0 * _f64(pi);
    const amp1: f64 = 0.12 + unitFromU64(hashCell(seed, cell_x, cell_y, 0x203)) * 0.14;
    const amp2: f64 = 0.06 + unitFromU64(hashCell(seed, cell_x, cell_y, 0x204)) * 0.09;

    var waypoints: [waypoint_count][3]f64 = undefined;
    var snow_votes: u32 = if (best_snow) 1 else 0;
    var bad_points: u32 = 0;

    for (0..waypoint_count) |i| {
        const theta: f64 = (_f64(i) / _f64(waypoint_count)) * 2.0 * _f64(pi);
        const mod: f64 = 1.0 + amp1 * _f64(sinRad(_f32(2.0 * theta + phase1))) +
            amp2 * _f64(sinRad(_f32(3.0 * theta + phase2)));
        const dir_x: f64 = _f64(cosRad(_f32(theta)));
        const dir_y: f64 = _f64(sinRad(_f32(theta)));

        // Pull slightly inward if outer ring hits water or a steep cliff.
        var placed: bool = false;
        const scales = [_]f64{ 1.0, 0.80, 0.60, 0.42 };
        for (scales) |sc| {
            const wx: f64 = best_anchor_x + dir_x * r_base * mod * sc;
            const wy: f64 = best_anchor_y + dir_y * r_base * mod * sc;
            const s: SurfaceSample = sampleSurfaceZ(gen, wx, wy);
            if (s.col.isWet()) {
                continue;
            }
            if (s.col.biome.kind == .ocean) {
                continue;
            }
            if (i > 0 and @abs(s.z_m - waypoints[i - 1][2]) > 2.4) {
                continue;
            }
            waypoints[i] = .{ wx, wy, s.z_m };
            if (s.col.biome.top_block_type == gen.blocks.snow or s.col.biome.kind == .snow_tundra) {
                snow_votes += 1;
            }
            placed = true;
            break;
        }
        if (!placed) {
            bad_points += 1;
            if (bad_points > 3) {
                return null;
            }
            waypoints[i] = .{ best_anchor_x + dir_x * 4.0, best_anchor_y + dir_y * 4.0, best_anchor_z };
        }
    }

    // Verify closing seam height is walkable too.
    if (@abs(waypoints[0][2] - waypoints[waypoint_count - 1][2]) > 2.8) {
        return null;
    }

    var cum_dist_m: [waypoint_count + 1]f32 = @splat(0.0);
    var min_xy: [2]f64 = .{ waypoints[0][0], waypoints[0][1] };
    var max_xy: [2]f64 = .{ waypoints[0][0], waypoints[0][1] };
    var total_dist: f32 = 0.0;
    for (0..waypoint_count) |i| {
        const j: usize = (i + 1) % waypoint_count;
        const a: [3]f64 = waypoints[i];
        const b: [3]f64 = waypoints[j];
        min_xy[0] = @min(min_xy[0], a[0]);
        min_xy[1] = @min(min_xy[1], a[1]);
        max_xy[0] = @max(max_xy[0], a[0]);
        max_xy[1] = @max(max_xy[1], a[1]);
        const dx: f64 = b[0] - a[0];
        const dy: f64 = b[1] - a[1];
        const dz: f64 = b[2] - a[2];
        total_dist += _f32(@sqrt(dx * dx + dy * dy + dz * dz));
        cum_dist_m[i + 1] = total_dist;
    }
    if (total_dist < 45.0 or total_dist > 180.0) {
        return null;
    }

    // Pick 3 evenly spread pinch-point indices around the loop for denser natural signs (D4).
    const base_pinch: usize = @intCast(hashCell(seed, cell_x, cell_y, 0x305) % waypoint_count);
    const pinch_points: [pinch_point_count]u8 = .{
        @intCast(base_pinch % waypoint_count),
        @intCast((base_pinch + 7) % waypoint_count),
        @intCast((base_pinch + 13) % waypoint_count),
    };

    return .{
        .id = rabbit_id,
        .cell_x = cell_x,
        .cell_y = cell_y,
        .band = band,
        .is_snow_coat = snow_votes >= (waypoint_count / 2),
        .anchor = .{ best_anchor_x, best_anchor_y, best_anchor_z },
        .waypoints = waypoints,
        .cum_dist_m = cum_dist_m,
        .perimeter_m = total_dist,
        .pinch_points = pinch_points,
        .bounds_min_xy = min_xy,
        .bounds_max_xy = max_xy,
    };
}

fn pickSpawnDistAwayFrom(terr: *const RabbitTerritory, players: []const PlayerPresence) f32 {
    var best_s: f32 = 0.0;
    var best_min_sq: f64 = -1.0;
    for (0..waypoint_count) |i| {
        const wp: [3]f64 = terr.waypoints[i];
        const d_sq: f64 = minPlayerDistSqXY(wp, players);
        if (d_sq > best_min_sq) {
            best_min_sq = d_sq;
            best_s = terr.cum_dist_m[i];
        }
    }
    return best_s;
}

fn nextRngUnit(rng_state: *u64) f64 {
    rng_state.* = mix64(rng_state.*);
    return unitFromU64(rng_state.*);
}

fn nearestThreatPlayer(
    pos: [3]f64,
    players: []const PlayerPresence,
) ?ThreatInfo {
    if (players.len == 0) {
        return null;
    }
    var best_sq: f64 = 1e18;
    var best_p: PlayerPresence = players[0];
    for (players) |p| {
        const d_sq: f64 = distSq2(pos[0], pos[1], p.pos[0], p.pos[1]);
        if (d_sq < best_sq) {
            best_sq = d_sq;
            best_p = p;
        }
    }
    return .{ .dist_m = @sqrt(best_sq), .player = best_p };
}

fn shouldBoltFrom(threat_dist_m: f64, p: PlayerPresence) bool {
    const flee_r: f64 = if (p.is_sprinting)
        flee_radius_sprinting_m
    else if (p.is_crouched)
        flee_radius_crouched_m
    else
        flee_radius_upright_m;
    return threat_dist_m < flee_r;
}

fn startFleeing(
    rabbit: *LiveRabbit,
    gen: *const TerrainGenerator,
    threat_pos: [3]f64,
) void {
    rabbit.mode = .fleeing;
    rabbit.flee_origin = rabbit.pos;
    var dx: f64 = rabbit.pos[0] - threat_pos[0];
    var dy: f64 = rabbit.pos[1] - threat_pos[1];
    const d: f64 = @sqrt(dx * dx + dy * dy);
    if (d > 1e-4) {
        dx /= d;
        dy /= d;
    } else {
        dx = 1.0;
        dy = 0.0;
    }
    // Slight deterministic lateral angle so fleeing rabbits weave naturally into trees.
    const jitter: f32 = _f32((nextRngUnit(&rabbit.rng_state) - 0.5) * 0.70);
    const c: f64 = _f64(cosRad(jitter));
    const s: f64 = _f64(sinRad(jitter));
    const fx: f64 = dx * c - dy * s;
    const fy: f64 = dx * s + dy * c;
    const tx: f64 = rabbit.pos[0] + fx * 48.0;
    const ty: f64 = rabbit.pos[1] + fy * 48.0;
    const tz: f64 = sampleSurfaceZ(gen, tx, ty).z_m;
    rabbit.target_pos = .{ tx, ty, tz };
    rabbit.yaw_rad = atan2Rad(_f32(fy), _f32(fx));
}

fn stepOneLiveRabbit(
    rabbit: *LiveRabbit,
    terr: *const RabbitTerritory,
    gen: *const TerrainGenerator,
    dt_s: f32,
    players: []const PlayerPresence,
) bool {
    var bolted_now: bool = false;
    const threat_opt: ?ThreatInfo = nearestThreatPlayer(rabbit.pos, players);

    // Check spook transitions from calm / returning / hiding states.
    if (threat_opt) |threat| {
        if (rabbit.mode != .fleeing) {
            if (shouldBoltFrom(threat.dist_m, threat.player)) {
                startFleeing(rabbit, gen, threat.player.pos);
                bolted_now = true;
            } else if ((rabbit.mode == .runway_loop or rabbit.mode == .graze_wander) and
                threat.dist_m < alert_radius_m)
            {
                rabbit.mode = .alert;
                rabbit.mode_timer_s = 0.45 + _f32(nextRngUnit(&rabbit.rng_state) * 0.55);
            }
        }
    }

    switch (rabbit.mode) {
        .runway_loop => {
            rabbit.ear_fold = @max(0.0, rabbit.ear_fold - dt_s * 3.0);
            if (rabbit.mode_timer_s > 0.0) {
                rabbit.mode_timer_s = @max(0.0, rabbit.mode_timer_s - dt_s);
                rabbit.hop_phase = 0.0;
                return bolted_now;
            }
            const step_m: f32 = loop_hop_speed_mps * dt_s;
            const dir_f: f32 = if (rabbit.loop_dir >= 0) 1.0 else -1.0;
            rabbit.loop_dist_m = @mod(rabbit.loop_dist_m + dir_f * step_m + terr.perimeter_m, terr.perimeter_m);
            const sample: LoopSample = terr.sampleLoop(rabbit.loop_dist_m);
            rabbit.pos = sample.pos;
            rabbit.yaw_rad = atan2Rad(sample.tangent_xy[1] * dir_f, sample.tangent_xy[0] * dir_f);
            rabbit.hop_phase = @mod(rabbit.hop_phase + dt_s * 3.4, 1.0);

            rabbit.next_decision_dist_m -= step_m;
            if (rabbit.next_decision_dist_m <= 0.0) {
                const roll: f64 = nextRngUnit(&rabbit.rng_state);
                rabbit.next_decision_dist_m = 14.0 + _f32(nextRngUnit(&rabbit.rng_state) * 20.0);
                if (roll < 0.25) {
                    // ~25% of calm decisions: brief random off-loop grazing excursion (`5-14 m`).
                    const ang: f32 = _f32(nextRngUnit(&rabbit.rng_state) * 2.0 * _f64(pi));
                    const rad: f64 = 5.0 + nextRngUnit(&rabbit.rng_state) * 9.0;
                    const gx: f64 = rabbit.pos[0] + _f64(cosRad(ang)) * rad;
                    const gy: f64 = rabbit.pos[1] + _f64(sinRad(ang)) * rad;
                    const gs: SurfaceSample = sampleSurfaceZ(gen, gx, gy);
                    if (!gs.col.isWet() and @abs(gs.z_m - rabbit.pos[2]) <= 2.4) {
                        rabbit.mode = .graze_wander;
                        rabbit.target_pos = .{ gx, gy, gs.z_m };
                        rabbit.mode_timer_s = 3.0 + _f32(nextRngUnit(&rabbit.rng_state) * 5.0);
                    }
                } else if (roll < 0.55) {
                    // Pause briefly to nibble/listen, and sometimes reverse direction along the loop.
                    rabbit.mode_timer_s = 0.8 + _f32(nextRngUnit(&rabbit.rng_state) * 1.4);
                    if (nextRngUnit(&rabbit.rng_state) < 0.45) {
                        rabbit.loop_dir = -rabbit.loop_dir;
                    }
                }
            }
        },
        .graze_wander => {
            rabbit.ear_fold = @max(0.0, rabbit.ear_fold - dt_s * 3.0);
            const dx: f64 = rabbit.target_pos[0] - rabbit.pos[0];
            const dy: f64 = rabbit.target_pos[1] - rabbit.pos[1];
            const d: f64 = @sqrt(dx * dx + dy * dy);
            if (d > 0.35) {
                const move: f64 = @min(d, _f64(wander_hop_speed_mps * dt_s));
                rabbit.pos[0] += (dx / d) * move;
                rabbit.pos[1] += (dy / d) * move;
                rabbit.pos[2] = sampleSurfaceZ(gen, rabbit.pos[0], rabbit.pos[1]).z_m;
                rabbit.yaw_rad = atan2Rad(_f32(dy), _f32(dx));
                rabbit.hop_phase = @mod(rabbit.hop_phase + dt_s * 3.0, 1.0);
            } else {
                rabbit.hop_phase = 0.0;
                rabbit.mode_timer_s -= dt_s;
                if (rabbit.mode_timer_s <= 0.0) {
                    const hit: LoopHit = terr.closestPointOnLoop(rabbit.pos[0], rabbit.pos[1]);
                    rabbit.target_pos = hit.pos;
                    rabbit.loop_dist_m = hit.loop_dist_m;
                    rabbit.mode = .returning;
                }
            }
        },
        .alert => {
            rabbit.ear_fold = 0.0;
            rabbit.hop_phase = 0.0;
            rabbit.mode_timer_s -= dt_s;
            if (rabbit.mode_timer_s <= 0.0) {
                if (threat_opt) |threat| {
                    if (threat.dist_m < alert_radius_m) {
                        startFleeing(rabbit, gen, threat.player.pos);
                        bolted_now = true;
                        return bolted_now;
                    }
                }
                rabbit.mode = .runway_loop;
            }
        },
        .fleeing => {
            rabbit.ear_fold = @min(1.0, rabbit.ear_fold + dt_s * 6.0);
            // Keep steering away if a player tries to cut the rabbit off.
            var dir_x: f64 = rabbit.target_pos[0] - rabbit.pos[0];
            var dir_y: f64 = rabbit.target_pos[1] - rabbit.pos[1];
            if (threat_opt) |threat| {
                if (threat.dist_m < flee_safe_distance_m) {
                    dir_x = rabbit.pos[0] - threat.player.pos[0];
                    dir_y = rabbit.pos[1] - threat.player.pos[1];
                }
            }
            const len: f64 = @sqrt(dir_x * dir_x + dir_y * dir_y);
            if (len > 1e-4) {
                const move: f64 = _f64(flee_speed_mps * dt_s);
                const nx: f64 = rabbit.pos[0] + (dir_x / len) * move;
                const ny: f64 = rabbit.pos[1] + (dir_y / len) * move;
                const ns: SurfaceSample = sampleSurfaceZ(gen, nx, ny);
                if (!ns.col.isWet()) {
                    rabbit.pos = .{ nx, ny, ns.z_m };
                } else {
                    // Turn 90 degrees along shoreline instead of running into water.
                    const sx: f64 = rabbit.pos[0] - (dir_y / len) * move;
                    const sy: f64 = rabbit.pos[1] + (dir_x / len) * move;
                    rabbit.pos = .{ sx, sy, sampleSurfaceZ(gen, sx, sy).z_m };
                }
                rabbit.yaw_rad = atan2Rad(_f32(dir_y), _f32(dir_x));
                rabbit.hop_phase = @mod(rabbit.hop_phase + dt_s * 6.5, 1.0);
            }
            const ran_sq: f64 = distSq2(
                rabbit.pos[0],
                rabbit.pos[1],
                rabbit.flee_origin[0],
                rabbit.flee_origin[1],
            );
            const ran_m: f64 = @sqrt(ran_sq);
            const threat_dist: f64 = if (threat_opt) |t| t.dist_m else 1e9;
            if (ran_m >= min_flee_run_m and threat_dist >= flee_safe_distance_m) {
                rabbit.mode = .hiding;
                rabbit.mode_timer_s = 20.0 + _f32(nextRngUnit(&rabbit.rng_state) * 20.0);
                rabbit.hop_phase = 0.0;
            }
        },
        .hiding => {
            rabbit.ear_fold = @max(0.0, rabbit.ear_fold - dt_s * 2.0);
            rabbit.hop_phase = 0.0;
            rabbit.mode_timer_s = @max(0.0, rabbit.mode_timer_s - dt_s);
            const threat_dist: f64 = if (threat_opt) |t| t.dist_m else 1e9;
            if (rabbit.mode_timer_s <= 0.0 and threat_dist >= return_clear_distance_m) {
                const hit: LoopHit = terr.closestPointOnLoop(rabbit.pos[0], rabbit.pos[1]);
                rabbit.target_pos = hit.pos;
                rabbit.loop_dist_m = hit.loop_dist_m;
                rabbit.mode = .returning;
            }
        },
        .returning => {
            rabbit.ear_fold = @max(0.0, rabbit.ear_fold - dt_s * 3.0);
            const dx: f64 = rabbit.target_pos[0] - rabbit.pos[0];
            const dy: f64 = rabbit.target_pos[1] - rabbit.pos[1];
            const d: f64 = @sqrt(dx * dx + dy * dy);
            if (d <= 0.45) {
                rabbit.pos = rabbit.target_pos;
                rabbit.mode = .runway_loop;
                rabbit.next_decision_dist_m = 14.0 + _f32(nextRngUnit(&rabbit.rng_state) * 18.0);
            } else {
                const move: f64 = @min(d, _f64(return_hop_speed_mps * dt_s));
                rabbit.pos[0] += (dx / d) * move;
                rabbit.pos[1] += (dy / d) * move;
                rabbit.pos[2] = sampleSurfaceZ(gen, rabbit.pos[0], rabbit.pos[1]).z_m;
                rabbit.yaw_rad = atan2Rad(_f32(dy), _f32(dx));
                rabbit.hop_phase = @mod(rabbit.hop_phase + dt_s * 4.2, 1.0);
            }
        },
    }
    return bolted_now;
}

/// Complete rabbit ecology, territory cache, live roaming simulation, and snare hazard manager.
pub const RabbitWorld = struct {
    allocator: Allocator,
    world_seed: u64,
    /// Cached procedural territories by `RabbitId` (populated on demand around players & snares).
    territories: AutoHashMapUnmanaged(RabbitId, ?RabbitTerritory) = .empty,
    /// Persistent rabbit status & accumulated hazard (only non-default entries written to `rabbits.bin`).
    records: AutoHashMapUnmanaged(RabbitId, RabbitRecord) = .empty,
    /// Transient active roaming rabbits currently within `active_sim_radius_m` of at least one player.
    live_rabbits: ArrayList(LiveRabbit) = .empty,
    /// All anchored snares currently in the world.
    snares: ArrayList(SnareRecord) = .empty,
    next_built_order: u32 = 1,
    last_world_sec: f64 = 0.0,
    has_last_world_sec: bool = false,

    pub fn init(allocator: Allocator, world_seed: u64) RabbitWorld {
        return .{
            .allocator = allocator,
            .world_seed = world_seed,
        };
    }

    pub fn deinit(self: *RabbitWorld) void {
        self.territories.deinit(self.allocator);
        self.records.deinit(self.allocator);
        self.live_rabbits.deinit(self.allocator);
        self.snares.deinit(self.allocator);
    }

    pub fn clear(self: *RabbitWorld, new_world_seed: u64) void {
        self.world_seed = new_world_seed;
        self.territories.clearRetainingCapacity();
        self.records.clearRetainingCapacity();
        self.live_rabbits.clearRetainingCapacity();
        self.snares.clearRetainingCapacity();
        self.next_built_order = 1;
        self.last_world_sec = 0.0;
        self.has_last_world_sec = false;
    }

    /// Fetch or lazily generate the procedural territory for macro-cell `(cell_x, cell_y)`.
    pub fn getOrCreateTerritory(
        self: *RabbitWorld,
        gen: *const TerrainGenerator,
        cell_x: i32,
        cell_y: i32,
    ) Allocator.Error!?*const RabbitTerritory {
        const id: RabbitId = rabbitIdForCell(cell_x, cell_y);
        if (id == invalid_rabbit_id) {
            return null;
        }
        const MapType = AutoHashMapUnmanaged(RabbitId, ?RabbitTerritory);
        const entry: MapType.GetOrPutResult = try self.territories.getOrPut(self.allocator, id);
        if (!entry.found_existing) {
            entry.value_ptr.* = generateTerritory(gen, cell_x, cell_y);
        }
        if (entry.value_ptr.*) |*terr| {
            return terr;
        }
        return null;
    }

    /// Return the persisted status of `rabbit_id` (`.alive` if untouched).
    pub fn rabbitStatus(self: *const RabbitWorld, rabbit_id: RabbitId) RabbitStatus {
        if (self.records.get(rabbit_id)) |rec| {
            return rec.status;
        }
        return .alive;
    }

    /// Return the trace visibility alpha (`1.0` fresh while alive, fades linearly over `1 day` after caught).
    pub fn traceVisibility(
        self: *const RabbitWorld,
        rabbit_id: RabbitId,
        world_time_sec: f64,
    ) f32 {
        const rec: RabbitRecord = self.records.get(rabbit_id) orelse return 1.0;
        if (rec.status == .alive) {
            return 1.0;
        }
        const age_s: f64 = @max(0.0, world_time_sec - rec.caught_world_sec);
        if (age_s >= depleted_trace_fade_s) {
            return 0.0;
        }
        return _f32(1.0 - age_s / depleted_trace_fade_s);
    }

    /// Find the nearest rabbit territory whose loop comes within `max_dist_m` horizontally of `(x, y)`.
    pub fn findNearestLoop(
        self: *RabbitWorld,
        gen: *const TerrainGenerator,
        x: f64,
        y: f64,
        max_dist_m: f64,
    ) Allocator.Error!?NearestLoopHit {
        const base_cell: [2]i32 = cellForWorldPos(x, y);
        var best_dist: f64 = max_dist_m + 1e-6;
        var best_id: RabbitId = invalid_rabbit_id;
        var best_s: f32 = 0.0;
        var best_yaw: f32 = 0.0;

        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            var dx: i32 = -1;
            while (dx <= 1) : (dx += 1) {
                const terr: *const RabbitTerritory = (try self.getOrCreateTerritory(
                    gen,
                    base_cell[0] + dx,
                    base_cell[1] + dy,
                )) orelse continue;
                // Quick AABB rejection before polyline scan.
                if (x < terr.bounds_min_xy[0] - max_dist_m or x > terr.bounds_max_xy[0] + max_dist_m or
                    y < terr.bounds_min_xy[1] - max_dist_m or y > terr.bounds_max_xy[1] + max_dist_m)
                {
                    continue;
                }
                const hit: LoopHit = terr.closestPointOnLoop(x, y);
                if (hit.dist_xy_m < best_dist) {
                    best_dist = hit.dist_xy_m;
                    best_id = terr.id;
                    best_s = hit.loop_dist_m;
                    best_yaw = hit.tangent_yaw;
                }
            }
        }
        if (best_id != invalid_rabbit_id) {
            return .{
                .rabbit_id = best_id,
                .dist_xy_m = best_dist,
                .loop_dist_m = best_s,
                .tangent_yaw = best_yaw,
            };
        }
        return null;
    }

    /// Check whether `aimed_id` belongs to a valid ground pile of `2 twigs + 1 bark cord` (Locked D1 & D2).
    /// Returns the matched `MakeSnarePile` ready for `[RMB] Make Snare` on any valid ground (even off-path:
    /// `paired_rabbit_id == invalid_rabbit_id` gives `0%` catch chance).
    pub fn findMakeSnarePile(
        self: *RabbitWorld,
        gen: *const TerrainGenerator,
        store: *const ThingStore,
        aimed_id: ThingId,
    ) Allocator.Error!?MakeSnarePile {
        const aimed: *const things.Thing = store.get(aimed_id) orelse return null;
        if (aimed.where != .loose) {
            return null;
        }
        if (aimed.kind != .twig and aimed.kind != .bark_cord) {
            return null;
        }

        // Reject if another snare is already built too close to this spot.
        const min_snare_sq: f64 = snare_min_build_spacing_m * snare_min_build_spacing_m;
        for (self.snares.items) |snare| {
            if (distSq2(aimed.place[0], aimed.place[1], snare.world_pos[0], snare.world_pos[1]) < min_snare_sq) {
                return null;
            }
        }

        const r_sq: f64 = pile_radius_xy_m * pile_radius_xy_m;
        var best_cord_id: ThingId = things.invalid_id;
        var best_cord_sq: f64 = 1e18;
        var twig_ids: [2]ThingId = .{ things.invalid_id, things.invalid_id };
        var twig_sq: [2]f64 = .{ 1e18, 1e18 };

        // Always include the aimed item itself as the anchor of its ingredient slot.
        if (aimed.kind == .bark_cord) {
            best_cord_id = aimed.id;
            best_cord_sq = -1.0;
        } else {
            twig_ids[0] = aimed.id;
            twig_sq[0] = -1.0;
        }

        for (store.items.items) |*item| {
            if (item.id == aimed.id or item.where != .loose) {
                continue;
            }
            if (@abs(item.place[2] - aimed.place[2]) > pile_height_z_m) {
                continue;
            }
            const d_sq: f64 = distSq2(item.place[0], item.place[1], aimed.place[0], aimed.place[1]);
            if (d_sq > r_sq) {
                continue;
            }
            if (item.kind == .bark_cord) {
                if (d_sq < best_cord_sq) {
                    best_cord_sq = d_sq;
                    best_cord_id = item.id;
                }
            } else if (item.kind == .twig) {
                if (d_sq < twig_sq[0]) {
                    twig_sq[1] = twig_sq[0];
                    twig_ids[1] = twig_ids[0];
                    twig_sq[0] = d_sq;
                    twig_ids[0] = item.id;
                } else if (d_sq < twig_sq[1]) {
                    twig_sq[1] = d_sq;
                    twig_ids[1] = item.id;
                }
            }
        }

        if (best_cord_id == things.invalid_id or
            twig_ids[0] == things.invalid_id or
            twig_ids[1] == things.invalid_id)
        {
            return null;
        }

        const t0: *const things.Thing = store.get(twig_ids[0]) orelse return null;
        const t1: *const things.Thing = store.get(twig_ids[1]) orelse return null;
        const cord: *const things.Thing = store.get(best_cord_id) orelse return null;
        const center: [3]f64 = .{
            (t0.place[0] + t1.place[0] + cord.place[0]) / 3.0,
            (t0.place[1] + t1.place[1] + cord.place[1]) / 3.0,
            @min(@min(t0.place[2], t1.place[2]), cord.place[2]),
        };

        var paired_id: RabbitId = invalid_rabbit_id;
        var facing_yaw: f32 = 0.0;
        if (try self.findNearestLoop(gen, center[0], center[1], snare_pair_radius_m)) |hit| {
            facing_yaw = hit.tangent_yaw + pi * 0.5;
            if (self.rabbitStatus(hit.rabbit_id) == .alive) {
                paired_id = hit.rabbit_id;
            }
        }

        return .{
            .twig_ids = twig_ids,
            .cord_id = best_cord_id,
            .center_pos = center,
            .facing_yaw = facing_yaw,
            .paired_rabbit_id = paired_id,
        };
    }

    /// Consume the matched pile (`2 twigs + 1 bark cord`) from `ThingStore` and build an anchored
    /// `.fast` `.rabbit_snare` at `pile.center_pos`.
    pub fn buildSnareFromPile(
        self: *RabbitWorld,
        store: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        pile: MakeSnarePile,
        now_tick: u64,
        player_positions: []const [3]f64,
    ) Allocator.Error!?ThingId {
        if (store.get(pile.twig_ids[0]) == null or
            store.get(pile.twig_ids[1]) == null or
            store.get(pile.cord_id) == null)
        {
            return null;
        }
        _ = store.remove(phys_world_opt, pile.twig_ids[0]);
        _ = store.remove(phys_world_opt, pile.twig_ids[1]);
        _ = store.remove(phys_world_opt, pile.cord_id);

        const turn: Quat = quatFromAxisAngle(.{ 0.0, 0.0, 1.0, 0.0 }, pile.facing_yaw);
        const snare_thing_id: ThingId = try store.spawn(
            phys_world_opt,
            .rabbit_snare,
            .fast,
            pile.center_pos,
            turn,
            .{},
            now_tick,
            player_positions,
        );
        const order: u32 = self.next_built_order;
        self.next_built_order +%= 1;
        try self.snares.append(self.allocator, .{
            .thing_id = snare_thing_id,
            .world_pos = pile.center_pos,
            .facing_yaw = pile.facing_yaw,
            .paired_rabbit_id = pile.paired_rabbit_id,
            .built_order = order,
            .state = .armed,
        });
        return snare_thing_id;
    }

    /// Find an anchored snare record by its linked `ThingId`.
    pub fn findSnareByThingId(self: *const RabbitWorld, thing_id: ThingId) ?*const SnareRecord {
        for (self.snares.items) |*s| {
            if (s.thing_id == thing_id) {
                return s;
            }
        }
        return null;
    }

    fn findSnareIndexByThingId(self: *const RabbitWorld, thing_id: ThingId) ?usize {
        for (self.snares.items, 0..) |s, idx| {
            if (s.thing_id == thing_id) {
                return idx;
            }
        }
        return null;
    }

    /// Harvest a caught rabbit from `snare_thing_id` (Locked D7):
    /// consumes the entire snare (all snare ingredients lost), permanently marks that rabbit `.removed`,
    /// and spawns a physical `.raw_rabbit` `Thing` at the snare spot (caller may move it into hands).
    pub fn harvestCaughtSnare(
        self: *RabbitWorld,
        store: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        snare_thing_id: ThingId,
        now_tick: u64,
        player_positions: []const [3]f64,
    ) Allocator.Error!?ThingId {
        const idx: usize = self.findSnareIndexByThingId(snare_thing_id) orelse return null;
        const snare: SnareRecord = self.snares.items[idx];
        if (snare.state != .caught) {
            return null;
        }
        _ = store.remove(phys_world_opt, snare_thing_id);
        _ = self.snares.swapRemove(idx);

        if (snare.paired_rabbit_id != invalid_rabbit_id) {
            if (self.records.getPtr(snare.paired_rabbit_id)) |rec| {
                rec.status = .removed;
            }
        }

        const meat_pos: [3]f64 = .{ snare.world_pos[0], snare.world_pos[1], snare.world_pos[2] + 0.15 };
        return try store.spawn(
            phys_world_opt,
            .raw_rabbit,
            .loose,
            meat_pos,
            .{ 0.0, 0.0, 0.0, 1.0 },
            .{},
            now_tick,
            player_positions,
        );
    }

    /// Dismantle an unused armed snare (Locked D7): removes the snare, consumes `bark_cord`,
    /// and drops `2` loose `.twig` `Thing`s onto the ground.
    pub fn dismantleArmedSnare(
        self: *RabbitWorld,
        store: *ThingStore,
        phys_world_opt: ?*physics.VoxelPhysicsWorld,
        snare_thing_id: ThingId,
        now_tick: u64,
        player_positions: []const [3]f64,
    ) Allocator.Error!?DismantleResult {
        const idx: usize = self.findSnareIndexByThingId(snare_thing_id) orelse return null;
        const snare: SnareRecord = self.snares.items[idx];
        if (snare.state != .armed) {
            return null;
        }
        _ = store.remove(phys_world_opt, snare_thing_id);
        _ = self.snares.swapRemove(idx);

        const pos0: [3]f64 = .{ snare.world_pos[0] - 0.14, snare.world_pos[1], snare.world_pos[2] + 0.08 };
        const pos1: [3]f64 = .{ snare.world_pos[0] + 0.14, snare.world_pos[1] + 0.06, snare.world_pos[2] + 0.08 };
        const id0: ThingId = try store.spawn(
            phys_world_opt,
            .twig,
            .loose,
            pos0,
            .{ 0.0, 0.0, 0.0, 1.0 },
            .{},
            now_tick,
            player_positions,
        );
        const id1: ThingId = try store.spawn(
            phys_world_opt,
            .twig,
            .loose,
            pos1,
            quatFromAxisAngle(.{ 0.0, 0.0, 1.0, 0.0 }, 0.7),
            .{},
            now_tick,
            player_positions,
        );
        return .{ .twig_ids = .{ id0, id1 } };
    }

    /// Compute the effective dimensionless hazard multiplier `sum(w_k * prox_k)` for `rabbit_id`,
    /// considering only armed snares paired to `rabbit_id` where all players are `>= spook_snare_radius_m`.
    /// Also fills `out_indices` and `out_weights` (up to `out_indices.len`) in build order.
    pub fn effectiveHazardForRabbit(
        self: *const RabbitWorld,
        rabbit_id: RabbitId,
        players: []const PlayerPresence,
        out_indices: []usize,
        out_weights: []f64,
    ) HazardSummary {
        const max_n: usize = @min(out_indices.len, out_weights.len);
        const spook_sq: f64 = spook_snare_radius_m * spook_snare_radius_m;

        // Collect all armed snares on this rabbit path and sort by `built_order`.
        var count: usize = 0;
        for (self.snares.items, 0..) |snare, idx| {
            if (snare.state != .armed or snare.paired_rabbit_id != rabbit_id) {
                continue;
            }
            if (count < max_n) {
                out_indices[count] = idx;
                count += 1;
            }
        }
        if (count == 0) {
            return .{ .total_mult = 0.0, .count = 0 };
        }
        // Small insertion sort by `built_order` (typically 1-4 snares per path).
        var i: usize = 1;
        while (i < count) : (i += 1) {
            const key_idx: usize = out_indices[i];
            const key_order: u32 = self.snares.items[key_idx].built_order;
            var j: usize = i;
            while (j > 0 and self.snares.items[out_indices[j - 1]].built_order > key_order) : (j -= 1) {
                out_indices[j] = out_indices[j - 1];
            }
            out_indices[j] = key_idx;
        }

        var total: f64 = 0.0;
        for (0..count) |rank| {
            const snare_idx: usize = out_indices[rank];
            const snare: SnareRecord = self.snares.items[snare_idx];
            var prox: f64 = 1.0;
            if (rank > 0) {
                var min_d_sq: f64 = 1e18;
                for (0..rank) |prev| {
                    const prev_snare: SnareRecord = self.snares.items[out_indices[prev]];
                    const d_sq: f64 = distSq2(
                        snare.world_pos[0],
                        snare.world_pos[1],
                        prev_snare.world_pos[0],
                        prev_snare.world_pos[1],
                    );
                    if (d_sq < min_d_sq) {
                        min_d_sq = d_sq;
                    }
                }
                prox = proximitySurpriseFactor(@sqrt(min_d_sq));
            }
            const is_spooked: bool = minPlayerDistSqXY(snare.world_pos, players) < spook_sq;
            const eff: f64 = if (is_spooked) 0.0 else pathRankWeight(rank) * prox;
            out_weights[rank] = eff;
            total += eff;
        }
        return .{ .total_mult = total, .count = count };
    }

    fn catchRabbitInSnare(
        self: *RabbitWorld,
        rabbit_id: RabbitId,
        snare_idx: usize,
        world_time_sec: f64,
    ) Allocator.Error!void {
        const winner: *SnareRecord = &self.snares.items[snare_idx];
        winner.state = .caught;
        const RecordMap = AutoHashMapUnmanaged(RabbitId, RabbitRecord);
        const entry: RecordMap.GetOrPutResult = try self.records.getOrPut(self.allocator, rabbit_id);
        if (!entry.found_existing) {
            entry.value_ptr.* = .{ .id = rabbit_id };
        }
        entry.value_ptr.status = .caught;
        entry.value_ptr.caught_world_sec = world_time_sec;
        entry.value_ptr.caught_by_snare = winner.thing_id;

        // Permanently remove from live roaming rabbits list.
        var li: usize = 0;
        while (li < self.live_rabbits.items.len) {
            if (self.live_rabbits.items[li].territory_id == rabbit_id) {
                _ = self.live_rabbits.swapRemove(li);
            } else {
                li += 1;
            }
        }
    }

    fn findLiveRabbitMut(self: *RabbitWorld, rabbit_id: RabbitId) ?*LiveRabbit {
        for (self.live_rabbits.items) |*r| {
            if (r.territory_id == rabbit_id) {
                return r;
            }
        }
        return null;
    }

    /// Advance unattended snare hazard (even for completely unloaded chunks!) and step only the live
    /// rabbits currently within `active_sim_radius_m` of at least one player.
    pub fn step(
        self: *RabbitWorld,
        gen: *const TerrainGenerator,
        world_time_sec: f64,
        dt_s: f32,
        players: []const PlayerPresence,
    ) Allocator.Error!StepEvents {
        var events: StepEvents = .{};

        // 1. Unattended hazard accumulation (exact across arbitrary dt, sleep jumps, and unloaded chunks).
        const world_dt: f64 = if (self.has_last_world_sec and world_time_sec > self.last_world_sec)
            world_time_sec - self.last_world_sec
        else
            0.0;
        self.last_world_sec = world_time_sec;
        self.has_last_world_sec = true;

        if (world_dt > 0.0 and self.snares.items.len > 0) {
            var unique_rabbits: [64]RabbitId = undefined;
            var unique_count: usize = 0;
            for (self.snares.items) |snare| {
                if (snare.state != .armed or snare.paired_rabbit_id == invalid_rabbit_id) {
                    continue;
                }
                if (self.rabbitStatus(snare.paired_rabbit_id) != .alive) {
                    continue;
                }
                var seen: bool = false;
                for (unique_rabbits[0..unique_count]) |rid| {
                    if (rid == snare.paired_rabbit_id) {
                        seen = true;
                        break;
                    }
                }
                if (!seen and unique_count < unique_rabbits.len) {
                    unique_rabbits[unique_count] = snare.paired_rabbit_id;
                    unique_count += 1;
                }
            }

            var idx_buf: [16]usize = undefined;
            var w_buf: [16]f64 = undefined;
            const RecordMap = AutoHashMapUnmanaged(RabbitId, RabbitRecord);
            for (unique_rabbits[0..unique_count]) |rid| {
                const eff: HazardSummary = self.effectiveHazardForRabbit(rid, players, &idx_buf, &w_buf);
                if (eff.total_mult <= 0.0 or eff.count == 0) {
                    continue;
                }
                const rec_entry: RecordMap.GetOrPutResult = try self.records.getOrPut(self.allocator, rid);
                if (!rec_entry.found_existing) {
                    rec_entry.value_ptr.* = .{ .id = rid };
                }
                rec_entry.value_ptr.accumulated_hazard += base_hazard_per_s * eff.total_mult * world_dt;

                const threshold: f64 = catchThresholdForRabbit(self.world_seed, rid);
                if (rec_entry.value_ptr.accumulated_hazard < threshold) {
                    continue;
                }

                // If the rabbit is currently live in view (player watching quietly outside spook range),
                // wait for the live rabbit to hop through an armed snare for a rare live catch unless
                // a large time jump occurred (sleep/unloaded catch-up).
                const is_live_now: bool = self.findLiveRabbitMut(rid) != null;
                if (is_live_now and world_dt < 10.0) {
                    continue;
                }

                // Weighted deterministic selection among the active unattended snares.
                const pick_u: f64 = unitFromU64(mix64(
                    self.world_seed ^ @as(u64, rid) ^ @as(u64, @bitCast(world_time_sec)),
                )) * eff.total_mult;
                var acc: f64 = 0.0;
                var chosen_snare: usize = idx_buf[0];
                for (0..eff.count) |k| {
                    acc += w_buf[k];
                    if (pick_u <= acc) {
                        chosen_snare = idx_buf[k];
                        break;
                    }
                }
                try self.catchRabbitInSnare(rid, chosen_snare, world_time_sec);
                events.new_catches += 1;
            }
        }

        // 2. Loaded-only live rabbit simulation (zero simulation farther than `active_sim_radius_m`).
        for (self.live_rabbits.items) |*r| {
            r.seen_this_step = false;
        }

        const sim_r_sq: f64 = active_sim_radius_m * active_sim_radius_m;
        for (players) |p| {
            const pcell: [2]i32 = cellForWorldPos(p.pos[0], p.pos[1]);
            var cy: i32 = -1;
            while (cy <= 1) : (cy += 1) {
                var cx: i32 = -1;
                while (cx <= 1) : (cx += 1) {
                    const terr: *const RabbitTerritory = (try self.getOrCreateTerritory(
                        gen,
                        pcell[0] + cx,
                        pcell[1] + cy,
                    )) orelse continue;
                    if (self.rabbitStatus(terr.id) != .alive) {
                        continue;
                    }
                    // Skip territories whose entire loop AABB is outside `active_sim_radius_m`.
                    const clamped_x: f64 = clamp(p.pos[0], terr.bounds_min_xy[0], terr.bounds_max_xy[0]);
                    const clamped_y: f64 = clamp(p.pos[1], terr.bounds_min_xy[1], terr.bounds_max_xy[1]);
                    if (distSq2(p.pos[0], p.pos[1], clamped_x, clamped_y) > sim_r_sq) {
                        continue;
                    }
                    if (self.findLiveRabbitMut(terr.id)) |live| {
                        live.seen_this_step = true;
                    } else {
                        // Spawn on the far side of its loop from the approaching player so it never pops in underfoot.
                        const start_s: f32 = pickSpawnDistAwayFrom(terr, players);
                        const sample: LoopSample = terr.sampleLoop(start_s);
                        const seed_rng: u64 = mix64(self.world_seed ^ @as(u64, terr.id) ^ 0x4C49_5645);
                        try self.live_rabbits.append(self.allocator, .{
                            .territory_id = terr.id,
                            .mode = .runway_loop,
                            .pos = sample.pos,
                            .yaw_rad = atan2Rad(sample.tangent_xy[1], sample.tangent_xy[0]),
                            .loop_dist_m = start_s,
                            .loop_dir = if ((seed_rng & 1) == 0) 1 else -1,
                            .next_decision_dist_m = 14.0 + _f32(unitFromU64(seed_rng) * 18.0),
                            .rng_state = seed_rng,
                            .seen_this_step = true,
                        });
                    }
                }
            }
        }

        // Unload any rabbit no longer near any player.
        var ri: usize = 0;
        while (ri < self.live_rabbits.items.len) {
            if (!self.live_rabbits.items[ri].seen_this_step) {
                _ = self.live_rabbits.swapRemove(ri);
            } else {
                ri += 1;
            }
        }

        // Step active live rabbits.
        const step_dt: f32 = clamp(dt_s, 0.0, 0.25);
        if (step_dt <= 0.0) {
            return events;
        }
        var idx: usize = 0;
        while (idx < self.live_rabbits.items.len) {
            const rid: RabbitId = self.live_rabbits.items[idx].territory_id;
            const terr_opt: ?RabbitTerritory = self.territories.get(rid) orelse null;
            const terr: RabbitTerritory = terr_opt orelse {
                _ = self.live_rabbits.swapRemove(idx);
                continue;
            };
            const bolted: bool = stepOneLiveRabbit(&self.live_rabbits.items[idx], &terr, gen, step_dt, players);
            if (bolted) {
                events.rabbits_bolted += 1;
            }

            // Rare live catch: if the rabbit's hazard threshold is reached while quietly observed and
            // it hops across an armed snare on its path, catch it live on the spot!
            if (self.checkLiveSnareCatch(&self.live_rabbits.items[idx], players)) |snare_idx| {
                try self.catchRabbitInSnare(rid, snare_idx, world_time_sec);
                events.new_catches += 1;
                events.live_catches += 1;
                // `catchRabbitInSnare` removed this live rabbit; do not increment `idx`.
                continue;
            }
            idx += 1;
        }

        return events;
    }

    fn checkLiveSnareCatch(
        self: *const RabbitWorld,
        rabbit: *const LiveRabbit,
        players: []const PlayerPresence,
    ) ?usize {
        if (rabbit.mode != .runway_loop and rabbit.mode != .returning) {
            return null;
        }
        const rec: RabbitRecord = self.records.get(rabbit.territory_id) orelse return null;
        if (rec.status != .alive) {
            return null;
        }
        if (rec.accumulated_hazard < catchThresholdForRabbit(self.world_seed, rabbit.territory_id)) {
            return null;
        }
        const catch_sq: f64 = live_catch_radius_m * live_catch_radius_m;
        const spook_sq: f64 = spook_snare_radius_m * spook_snare_radius_m;
        for (self.snares.items, 0..) |snare, s_idx| {
            if (snare.state != .armed or snare.paired_rabbit_id != rabbit.territory_id) {
                continue;
            }
            if (minPlayerDistSqXY(snare.world_pos, players) < spook_sq) {
                continue;
            }
            if (distSq2(rabbit.pos[0], rabbit.pos[1], snare.world_pos[0], snare.world_pos[1]) <= catch_sq) {
                return s_idx;
            }
        }
        return null;
    }
};

// ============================================================================
// Persistence (`rabbits.bin` with `"OFTR"` magic, version 1, trailing CRC32)
// ============================================================================

fn writeU32Le(dst: []u8, val: u32) void {
    writeInt(u32, dst[0..4], val, .little);
}

fn writeU64Le(dst: []u8, val: u64) void {
    writeInt(u64, dst[0..8], val, .little);
}

fn writeF32Le(dst: []u8, val: f32) void {
    writeU32Le(dst, @bitCast(val));
}

fn writeF64Le(dst: []u8, val: f64) void {
    writeU64Le(dst, @bitCast(val));
}

fn readU32Le(src: []const u8) u32 {
    return readInt(u32, src[0..4], .little);
}

fn readU64Le(src: []const u8) u64 {
    return readInt(u64, src[0..8], .little);
}

fn readF32Le(src: []const u8) f32 {
    return @bitCast(readU32Le(src));
}

fn readF64Le(src: []const u8) f64 {
    return @bitCast(readU64Le(src));
}

fn isFiniteF64(val: f64) bool {
    return (val - val) == 0.0;
}

fn isFiniteF32(val: f32) bool {
    return (val - val) == 0.0;
}

/// Serialize all dynamic rabbit states and anchored snares into `rabbits.bin` with CRC32 integrity check.
pub fn encodeRabbitsBin(allocator: Allocator, world: *const RabbitWorld) Allocator.Error![]u8 {
    // Count only non-default rabbit records (status != alive or accumulated_hazard > 0).
    const RecordMap = AutoHashMapUnmanaged(RabbitId, RabbitRecord);
    var rec_count: usize = 0;
    var it: RecordMap.ValueIterator = world.records.valueIterator();
    while (it.next()) |rec| {
        if (rec.status != .alive or rec.accumulated_hazard > 0.0) {
            rec_count += 1;
        }
    }
    const snare_count: usize = world.snares.items.len;
    const total_bytes: usize = archive_header_bytes +
        rec_count * rabbit_record_bytes +
        snare_count * snare_record_bytes +
        archive_trailer_bytes;

    const buf: []u8 = try allocator.alloc(u8, total_bytes);
    @memcpy(buf[0..4], &archive_magic);
    writeU32Le(buf[4..8], archive_version);
    writeU32Le(buf[8..12], _u32(rec_count));
    writeU32Le(buf[12..16], _u32(snare_count));
    writeU32Le(buf[16..20], world.next_built_order);
    writeF64Le(buf[20..28], if (world.has_last_world_sec) world.last_world_sec else -1.0);

    var off: usize = archive_header_bytes;
    var rec_it: RecordMap.ValueIterator = world.records.valueIterator();
    while (rec_it.next()) |rec| {
        if (rec.status == .alive and rec.accumulated_hazard <= 0.0) {
            continue;
        }
        writeU32Le(buf[off .. off + 4], rec.id);
        buf[off + 4] = @backingInt(rec.status);
        buf[off + 5] = 0;
        buf[off + 6] = 0;
        buf[off + 7] = 0;
        writeU32Le(buf[off + 8 .. off + 12], rec.caught_by_snare);
        writeF64Le(buf[off + 12 .. off + 20], rec.accumulated_hazard);
        writeF64Le(buf[off + 20 .. off + 28], rec.caught_world_sec);
        off += rabbit_record_bytes;
    }

    for (world.snares.items) |snare| {
        writeU32Le(buf[off .. off + 4], snare.thing_id);
        writeU32Le(buf[off + 4 .. off + 8], snare.paired_rabbit_id);
        writeU32Le(buf[off + 8 .. off + 12], snare.built_order);
        buf[off + 12] = @backingInt(snare.state);
        buf[off + 13] = 0;
        buf[off + 14] = 0;
        buf[off + 15] = 0;
        writeF32Le(buf[off + 16 .. off + 20], snare.facing_yaw);
        writeU32Le(buf[off + 20 .. off + 24], 0);
        writeF64Le(buf[off + 24 .. off + 32], snare.world_pos[0]);
        writeF64Le(buf[off + 32 .. off + 40], snare.world_pos[1]);
        writeF64Le(buf[off + 40 .. off + 48], snare.world_pos[2]);
        off += snare_record_bytes;
    }

    const crc: u32 = Crc32.hash(buf[0..off]);
    writeU32Le(buf[off .. off + 4], crc);
    return buf;
}

/// Decode `rabbits.bin` into `out_world` after verifying magic, version, bounds, and CRC32.
pub fn decodeRabbitsBin(raw: []const u8, out_world: *RabbitWorld) ArchiveError!void {
    if (raw.len < archive_header_bytes + archive_trailer_bytes) {
        return error.CorruptRabbitsArchive;
    }
    if (!eql(u8, raw[0..4], &archive_magic)) {
        return error.CorruptRabbitsArchive;
    }
    const ver: u32 = readU32Le(raw[4..8]);
    if (ver != archive_version) {
        return error.UnsupportedRabbitsVersion;
    }
    const payload_end: usize = raw.len - archive_trailer_bytes;
    const stored_crc: u32 = readU32Le(raw[payload_end..]);
    if (Crc32.hash(raw[0..payload_end]) != stored_crc) {
        return error.CorruptRabbitsArchive;
    }

    const rec_count: u32 = readU32Le(raw[8..12]);
    const snare_count: u32 = readU32Le(raw[12..16]);
    if (rec_count > max_archive_records or snare_count > max_archive_records) {
        return error.CorruptRabbitsArchive;
    }
    const expected_len: usize = archive_header_bytes +
        @as(usize, rec_count) * rabbit_record_bytes +
        @as(usize, snare_count) * snare_record_bytes +
        archive_trailer_bytes;
    if (raw.len != expected_len) {
        return error.CorruptRabbitsArchive;
    }

    const next_order: u32 = readU32Le(raw[16..20]);
    const last_sec: f64 = readF64Le(raw[20..28]);
    if (!isFiniteF64(last_sec)) {
        return error.CorruptRabbitsArchive;
    }

    out_world.records.clearRetainingCapacity();
    out_world.snares.clearRetainingCapacity();
    out_world.live_rabbits.clearRetainingCapacity();
    out_world.next_built_order = @max(next_order, 1);
    if (last_sec >= 0.0) {
        out_world.last_world_sec = last_sec;
        out_world.has_last_world_sec = true;
    } else {
        out_world.last_world_sec = 0.0;
        out_world.has_last_world_sec = false;
    }

    var off: usize = archive_header_bytes;
    for (0..rec_count) |_| {
        const id: RabbitId = readU32Le(raw[off .. off + 4]);
        const status_raw: u8 = raw[off + 4];
        if (id == invalid_rabbit_id or status_raw > @backingInt(RabbitStatus.removed)) {
            return error.CorruptRabbitsArchive;
        }
        const caught_by: ThingId = readU32Le(raw[off + 8 .. off + 12]);
        const hazard: f64 = readF64Le(raw[off + 12 .. off + 20]);
        const caught_sec: f64 = readF64Le(raw[off + 20 .. off + 28]);
        if (!isFiniteF64(hazard) or hazard < 0.0 or !isFiniteF64(caught_sec) or caught_sec < 0.0) {
            return error.CorruptRabbitsArchive;
        }
        try out_world.records.put(out_world.allocator, id, .{
            .id = id,
            .status = @fromBackingInt(@intCast(status_raw)),
            .accumulated_hazard = hazard,
            .caught_world_sec = caught_sec,
            .caught_by_snare = caught_by,
        });
        off += rabbit_record_bytes;
    }

    for (0..snare_count) |_| {
        const thing_id: ThingId = readU32Le(raw[off .. off + 4]);
        const paired_id: RabbitId = readU32Le(raw[off + 4 .. off + 8]);
        const built_order: u32 = readU32Le(raw[off + 8 .. off + 12]);
        const state_raw: u8 = raw[off + 12];
        if (thing_id == things.invalid_id or state_raw > @backingInt(SnareState.caught)) {
            return error.CorruptRabbitsArchive;
        }
        const yaw: f32 = readF32Le(raw[off + 16 .. off + 20]);
        const px: f64 = readF64Le(raw[off + 24 .. off + 32]);
        const py: f64 = readF64Le(raw[off + 32 .. off + 40]);
        const pz: f64 = readF64Le(raw[off + 40 .. off + 48]);
        if (!isFiniteF32(yaw) or !isFiniteF64(px) or !isFiniteF64(py) or !isFiniteF64(pz)) {
            return error.CorruptRabbitsArchive;
        }
        try out_world.snares.append(out_world.allocator, .{
            .thing_id = thing_id,
            .world_pos = .{ px, py, pz },
            .facing_yaw = yaw,
            .paired_rabbit_id = paired_id,
            .built_order = built_order,
            .state = @fromBackingInt(@intCast(state_raw)),
        });
        off += snare_record_bytes;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

fn findFirstTerritory(gen: *const TerrainGenerator) ?RabbitTerritory {
    var cy: i32 = -6;
    while (cy <= 6) : (cy += 1) {
        var cx: i32 = -6;
        while (cx <= 6) : (cx += 1) {
            if (generateTerritory(gen, cx, cy)) |terr| {
                return terr;
            }
        }
    }
    return null;
}

test "rabbits: cell id bijection and deterministic macro-cell territory validity" {
    try expectEqual(invalid_rabbit_id, rabbitIdForCell(40_000, 0));
    const id_neg: RabbitId = rabbitIdForCell(-12, 34);
    try expect(id_neg != invalid_rabbit_id);
    const decoded: [2]i32 = cellForRabbitId(id_neg).?;
    try expectEqual(@as(i32, -12), decoded[0]);
    try expectEqual(@as(i32, 34), decoded[1]);

    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);

    var found_count: u32 = 0;
    var valley_count: u32 = 0;
    var cy: i32 = -8;
    while (cy <= 8) : (cy += 1) {
        var cx: i32 = -8;
        while (cx <= 8) : (cx += 1) {
            if (generateTerritory(&gen, cx, cy)) |terr| {
                found_count += 1;
                if (terr.band == .valley) {
                    valley_count += 1;
                }
                // Deterministic regeneration matches bit for bit.
                const again: RabbitTerritory = generateTerritory(&gen, cx, cy).?;
                try expectEqual(terr.id, again.id);
                try expectEqual(terr.perimeter_m, again.perimeter_m);
                try expect(terr.perimeter_m >= 45.0 and terr.perimeter_m <= 180.0);
                // Every waypoint lies inside its macro-cell with dry, continuous elevation.
                for (terr.waypoints) |wp| {
                    const bx: i32 = @floor(wp[0] * _f64(voxel.blocks_per_m));
                    const by: i32 = @floor(wp[1] * _f64(voxel.blocks_per_m));
                    const col: terrain.ColumnSample = gen.sampleColumn(bx, by);
                    try expect(!col.isWet());
                }
            }
        }
    }
    // 17 x 17 = 289 cells: rare enough to feel special, common enough to find valley clusters.
    try expect(found_count >= 15 and found_count <= 140);
    try expect(valley_count >= 5);
}

test "rabbits: live rabbit bolts faster than player sprint, hides, and returns to its loop" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    const terr: RabbitTerritory = findFirstTerritory(&gen) orelse return error.TestUnexpectedResult;

    var world: RabbitWorld = .init(testing_allocator, gen.world_seed);
    defer world.deinit();

    // Far away (> 96 m): zero rabbits simulated.
    const far_player = [_]PlayerPresence{.{ .pos = .{ terr.anchor[0] + 220.0, terr.anchor[1], terr.anchor[2] } }};
    _ = try world.step(&gen, 10.0, 0.1, &far_player);
    try expectEqual(@as(usize, 0), world.live_rabbits.items.len);

    // Approach within active sim radius (~40 m away): rabbit spawns calmly on its loop.
    var p_pos: [3]f64 = .{ terr.anchor[0] + 40.0, terr.anchor[1], terr.anchor[2] };
    _ = try world.step(&gen, 11.0, 0.1, &.{.{ .pos = p_pos }});
    try expectEqual(@as(usize, 1), world.live_rabbits.items.len);
    try expectEqual(RabbitMode.runway_loop, world.live_rabbits.items[0].mode);

    // Sprint straight at the rabbit from 12 m away: it must bolt and open distance against a 4.5 m/s sprinter!
    const r0: [3]f64 = world.live_rabbits.items[0].pos;
    p_pos = .{ r0[0] + 12.0, r0[1], r0[2] };
    var t_sec: f64 = 12.0;
    const bolt_ev: StepEvents = try world.step(&gen, t_sec, 0.05, &.{.{ .pos = p_pos, .is_sprinting = true }});
    try expectEqual(@as(u32, 1), bolt_ev.rabbits_bolted);
    try expectEqual(RabbitMode.fleeing, world.live_rabbits.items[0].mode);

    const start_gap: f64 = @sqrt(distSq2(r0[0], r0[1], p_pos[0], p_pos[1]));
    for (0..60) |_| {
        // Player sprints at 4.5 m/s directly toward the rabbit.
        const rp: [3]f64 = world.live_rabbits.items[0].pos;
        const dx: f64 = rp[0] - p_pos[0];
        const dy: f64 = rp[1] - p_pos[1];
        const d: f64 = @sqrt(dx * dx + dy * dy);
        if (d > 0.1) {
            p_pos[0] += (dx / d) * (4.5 * 0.05);
            p_pos[1] += (dy / d) * (4.5 * 0.05);
        }
        t_sec += 0.05;
        _ = try world.step(&gen, t_sec, 0.05, &.{.{ .pos = p_pos, .is_sprinting = true }});
    }
    const end_r: [3]f64 = world.live_rabbits.items[0].pos;
    const end_gap: f64 = @sqrt(distSq2(end_r[0], end_r[1], p_pos[0], p_pos[1]));
    try expect(end_gap > start_gap + 10.0);

    // Move player back to 65 m away (still loaded, outside spook/return radius): rabbit finishes hiding & returns.
    p_pos = .{ terr.anchor[0] + 65.0, terr.anchor[1], terr.anchor[2] };
    var returned_to_loop: bool = false;
    for (0..400) |_| {
        t_sec += 0.2;
        _ = try world.step(&gen, t_sec, 0.2, &.{.{ .pos = p_pos }});
        if (world.live_rabbits.items.len == 1 and world.live_rabbits.items[0].mode == .runway_loop) {
            returned_to_loop = true;
            break;
        }
    }
    try expect(returned_to_loop);
}

test "rabbits: ground pile matching (D1/D2), off-path build, harvest and dismantle (D7)" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    const terr: RabbitTerritory = findFirstTerritory(&gen) orelse return error.TestUnexpectedResult;

    var world: RabbitWorld = .init(testing_allocator, gen.world_seed);
    defer world.deinit();
    var store: ThingStore = .init(testing_allocator);
    defer store.deinit();

    const wp: [3]f64 = terr.waypoints[0];
    const players_m = [_][3]f64{wp};
    const id_q: Quat = .{ 0.0, 0.0, 0.0, 1.0 };

    // Missing cord: no snare pile.
    const t1: ThingId = try store.spawn(null, .twig, .loose, wp, id_q, .{}, 1, &players_m);
    const t2: ThingId = try store.spawn(null, .twig, .loose, .{ wp[0] + 0.2, wp[1], wp[2] }, id_q, .{}, 2, &players_m);
    try expect((try world.findMakeSnarePile(&gen, &store, t1)) == null);

    // Cord dropped too far (2.0 m > 0.75 m): still no pile.
    const far_cord: ThingId = try store.spawn(
        null,
        .bark_cord,
        .loose,
        .{ wp[0] + 2.0, wp[1], wp[2] },
        id_q,
        .{},
        3,
        &players_m,
    );
    try expect((try world.findMakeSnarePile(&gen, &store, t1)) == null);
    _ = store.remove(null, far_cord);

    // Cord dropped right on the pile: valid pile paired to this territory!
    const cord: ThingId = try store.spawn(
        null,
        .bark_cord,
        .loose,
        .{ wp[0] + 0.1, wp[1] + 0.1, wp[2] },
        id_q,
        .{},
        4,
        &players_m,
    );
    const pile: MakeSnarePile = (try world.findMakeSnarePile(&gen, &store, cord)) orelse
        return error.TestUnexpectedResult;
    try expectEqual(terr.id, pile.paired_rabbit_id);
    try expectEqual(cord, pile.cord_id);
    try expect((pile.twig_ids[0] == t1 and pile.twig_ids[1] == t2) or
        (pile.twig_ids[0] == t2 and pile.twig_ids[1] == t1));

    // Build snare: consumes 2 twigs + 1 cord and spawns 1 fast `.rabbit_snare`.
    const snare_id: ThingId = (try world.buildSnareFromPile(&store, null, pile, 5, &players_m)).?;
    try expect(store.get(t1) == null and store.get(t2) == null and store.get(cord) == null);
    try expectEqual(ThingKind.rabbit_snare, store.get(snare_id).?.kind);
    try expectEqual(@as(usize, 1), world.snares.items.len);

    // Dismantle unused armed snare (D7): loses bark_cord, drops 2 loose twigs.
    const dis: DismantleResult = (try world.dismantleArmedSnare(&store, null, snare_id, 6, &players_m)).?;
    try expect(store.get(snare_id) == null);
    try expectEqual(@as(usize, 0), world.snares.items.len);
    try expectEqual(ThingKind.twig, store.get(dis.twig_ids[0]).?.kind);
    try expectEqual(ThingKind.twig, store.get(dis.twig_ids[1]).?.kind);

    // Off-path placement (D2): still allowed, pairs to `invalid_rabbit_id` (0% catch).
    const off_pos: [3]f64 = .{ wp[0] + 95.0, wp[1] + 95.0, wp[2] };
    const ot1: ThingId = try store.spawn(null, .twig, .loose, off_pos, id_q, .{}, 7, &players_m);
    const ot2: ThingId = try store.spawn(
        null,
        .twig,
        .loose,
        .{ off_pos[0] + 0.1, off_pos[1], off_pos[2] },
        id_q,
        .{},
        8,
        &players_m,
    );
    const oc: ThingId = try store.spawn(
        null,
        .bark_cord,
        .loose,
        .{ off_pos[0], off_pos[1] + 0.1, off_pos[2] },
        id_q,
        .{},
        9,
        &players_m,
    );
    const off_pile: MakeSnarePile = (try world.findMakeSnarePile(&gen, &store, ot1)) orelse
        return error.TestUnexpectedResult;
    try expectEqual(invalid_rabbit_id, off_pile.paired_rabbit_id);
    _ = ot2;
    _ = oc;
}

test "rabbits: 30% base daily catch rate, spacing surprise penalty, diminishing weights, permanent removal" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    const far = [_]PlayerPresence{.{ .pos = .{ 9_999.0, 9_999.0, 0.0 } }};

    // 1000-trial Monte Carlo check across independent seeds:
    //   1 snare           -> ~30.0%
    //   2 clumped (2 m)   -> ~30.0% (no surprise bonus!)
    //   2 spaced (30 m)   -> ~45.5%
    //   3 spaced (30 m)   -> ~52.7%
    const trials: u32 = 1000;
    var catches_1: u32 = 0;
    var catches_2_clumped: u32 = 0;
    var catches_2_spaced: u32 = 0;
    var catches_3_spaced: u32 = 0;
    const rid: RabbitId = rabbitIdForCell(3, 5);

    for (0..trials) |trial_idx| {
        const seed: u64 = 0x1000 + @as(u64, trial_idx) * 7919;

        // 1 snare for 1 full day (1200 s).
        {
            var w: RabbitWorld = .init(testing_allocator, seed);
            defer w.deinit();
            try w.snares.append(testing_allocator, .{
                .thing_id = 1,
                .world_pos = .{ 0.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 1,
            });
            _ = try w.step(&gen, 0.0, 0.0, &far);
            const ev: StepEvents = try w.step(&gen, day_duration_s, 0.0, &far);
            catches_1 += ev.new_catches;
        }
        // 2 clumped snares (2 m apart <= 4 m): exact same 30% rate as 1 snare, never > 1 catch.
        {
            var w: RabbitWorld = .init(testing_allocator, seed);
            defer w.deinit();
            try w.snares.append(testing_allocator, .{
                .thing_id = 1,
                .world_pos = .{ 0.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 1,
            });
            try w.snares.append(testing_allocator, .{
                .thing_id = 2,
                .world_pos = .{ 2.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 2,
            });
            _ = try w.step(&gen, 0.0, 0.0, &far);
            const ev: StepEvents = try w.step(&gen, day_duration_s, 0.0, &far);
            try expect(ev.new_catches <= 1);
            catches_2_clumped += ev.new_catches;
        }
        // 2 well-spaced snares (30 m apart >= 25 m): ~45.5%.
        {
            var w: RabbitWorld = .init(testing_allocator, seed);
            defer w.deinit();
            try w.snares.append(testing_allocator, .{
                .thing_id = 1,
                .world_pos = .{ 0.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 1,
            });
            try w.snares.append(testing_allocator, .{
                .thing_id = 2,
                .world_pos = .{ 30.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 2,
            });
            _ = try w.step(&gen, 0.0, 0.0, &far);
            const ev: StepEvents = try w.step(&gen, day_duration_s, 0.0, &far);
            try expect(ev.new_catches <= 1);
            catches_2_spaced += ev.new_catches;
        }
        // 3 well-spaced snares (30 m triangle): ~52.7%.
        {
            var w: RabbitWorld = .init(testing_allocator, seed);
            defer w.deinit();
            try w.snares.append(testing_allocator, .{
                .thing_id = 1,
                .world_pos = .{ 0.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 1,
            });
            try w.snares.append(testing_allocator, .{
                .thing_id = 2,
                .world_pos = .{ 30.0, 0.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 2,
            });
            try w.snares.append(testing_allocator, .{
                .thing_id = 3,
                .world_pos = .{ 15.0, 26.0, 0.0 },
                .facing_yaw = 0.0,
                .paired_rabbit_id = rid,
                .built_order = 3,
            });
            _ = try w.step(&gen, 0.0, 0.0, &far);
            const ev: StepEvents = try w.step(&gen, day_duration_s, 0.0, &far);
            try expect(ev.new_catches <= 1);
            catches_3_spaced += ev.new_catches;
        }
    }

    // Exact identity between 1 snare and 2 clumped snares (0% surprise bonus within 4 m).
    try expectEqual(catches_1, catches_2_clumped);
    try expect(catches_1 >= 255 and catches_1 <= 345);
    try expect(catches_2_spaced >= 405 and catches_2_spaced <= 505);
    try expect(catches_3_spaced >= 475 and catches_3_spaced <= 575);
    try expect(catches_3_spaced > catches_2_spaced and catches_2_spaced > catches_1);

    // Permanent removal + harvest consumes all snare ingredients (D7).
    var w: RabbitWorld = .init(testing_allocator, 0xBEEF);
    defer w.deinit();
    var store: ThingStore = .init(testing_allocator);
    defer store.deinit();
    const s_tid: ThingId = try store.spawn(
        null,
        .rabbit_snare,
        .fast,
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0, 1.0 },
        .{},
        1,
        &.{},
    );
    try w.snares.append(testing_allocator, .{
        .thing_id = s_tid,
        .world_pos = .{ 0.0, 0.0, 0.0 },
        .facing_yaw = 0.0,
        .paired_rabbit_id = rid,
        .built_order = 1,
    });
    _ = try w.step(&gen, 0.0, 0.0, &far);
    // Advance 30 days -> guaranteed catch.
    const caught_ev: StepEvents = try w.step(&gen, day_duration_s * 30.0, 0.0, &far);
    try expectEqual(@as(u32, 1), caught_ev.new_catches);
    try expectEqual(RabbitStatus.caught, w.rabbitStatus(rid));
    try expectEqual(SnareState.caught, w.findSnareByThingId(s_tid).?.state);

    // Harvest consumes snare completely and yields 1 `raw_rabbit`; rabbit stays permanently `.removed`.
    const meat_id: ThingId = (try w.harvestCaughtSnare(&store, null, s_tid, 10, &.{})).?;
    try expect(store.get(s_tid) == null);
    try expectEqual(ThingKind.raw_rabbit, store.get(meat_id).?.kind);
    try expectEqual(@as(usize, 1), store.count());
    try expectEqual(@as(usize, 0), w.snares.items.len);
    try expectEqual(RabbitStatus.removed, w.rabbitStatus(rid));
    try expect(w.traceVisibility(rid, day_duration_s * 30.5) > 0.4);
    try expectEqual(@as(f32, 0.0), w.traceVisibility(rid, day_duration_s * 32.0));
}

test "rabbits: rabbits.bin roundtrip and CRC32 corruption rejection" {
    var src_world: RabbitWorld = .init(testing_allocator, 0x1234_5678);
    defer src_world.deinit();
    src_world.next_built_order = 7;
    src_world.last_world_sec = 4321.5;
    src_world.has_last_world_sec = true;
    const rid1: RabbitId = rabbitIdForCell(1, -2);
    const rid2: RabbitId = rabbitIdForCell(-4, 9);
    try src_world.records.put(testing_allocator, rid1, .{
        .id = rid1,
        .status = .caught,
        .accumulated_hazard = 1.42,
        .caught_world_sec = 2100.0,
        .caught_by_snare = 42,
    });
    try src_world.records.put(testing_allocator, rid2, .{
        .id = rid2,
        .status = .alive,
        .accumulated_hazard = 0.25,
    });
    try src_world.snares.append(testing_allocator, .{
        .thing_id = 42,
        .world_pos = .{ 123.5, -456.25, 18.0 },
        .facing_yaw = 1.25,
        .paired_rabbit_id = rid1,
        .built_order = 3,
        .state = .caught,
    });

    const bytes: []u8 = try encodeRabbitsBin(testing_allocator, &src_world);
    defer testing_allocator.free(bytes);

    var dst_world: RabbitWorld = .init(testing_allocator, 0x1234_5678);
    defer dst_world.deinit();
    try decodeRabbitsBin(bytes, &dst_world);

    try expectEqual(@as(u32, 7), dst_world.next_built_order);
    try expectEqual(@as(f64, 4321.5), dst_world.last_world_sec);
    try expectEqual(RabbitStatus.caught, dst_world.rabbitStatus(rid1));
    try expectEqual(@as(ThingId, 42), dst_world.records.get(rid1).?.caught_by_snare);
    try expectEqual(@as(f64, 0.25), dst_world.records.get(rid2).?.accumulated_hazard);
    try expectEqual(@as(usize, 1), dst_world.snares.items.len);
    try expectEqual(SnareState.caught, dst_world.snares.items[0].state);
    try expectEqual(@as(f64, 123.5), dst_world.snares.items[0].world_pos[0]);

    // Flipping any byte trips CRC32.
    bytes[bytes.len / 2] ^= 0x5A;
    try expect(decodeRabbitsBin(bytes, &dst_world) == error.CorruptRabbitsArchive);
}
