//! Outfirst Trails Backcountry Simulation (`examples/cubyz/backcountry.zig`)
//!
//! Pure-Zig, zero-global engine for firecraft, cooking, wayfinding and what the hiker needs,
//! layered cleanly on top of Cubyz's voxel world and `zimrphysics`.
//!
//! What lives in this module:
//!   - **Physics-Driven Freeform Firewood & Emergent `FireElement`s:** Twigs, medium branches, and
//!     thick logs exist as real `zimrphysics` rigid bodies (with collider half-extents >= 0.046 m
//!     to avoid `penetration_slop` sinking, and explicit wake-before-`removeBody` on burnout so
//!     upper logs physically tumble into the embers). Matches ignite the exact body-local raycast
//!     hit point; flames multiply along branches and jump upward via convection onto larger logs.
//!   - **Stasis Dehydration & Forest-Floor Deadfall Scatter:** Firewood whose land is not there in full
//!     detail dehydrates out of `zimrphysics` into lightweight dormant records, its fire burns on, and
//!     it rehydrates seamlessly once the land has come back. Deterministic scatter over cells of 32 m
//!     (`GatheredScatterMask`) organically depletes local kindling.
//!   - **Physical Radiant Cooking:** Dropped or held wild rabbit & brook trout cook smoothly from
//!     raw -> sizzling -> golden cooked -> charred beside active `FireElement`s with zero UI menus.
//!   - **No-Map Wayfinding:** 4-color wind-fluttering tree trail flags, 1..5 stacked alpine stone
//!     cairns, and a spring-damped 3D handheld Brass Compass tracking magnetic North (+Y).
//!   - **20-Minute Asymmetric Day/Night Clock, and Two Lines of Text:** 15 min day / 5 min night on
//!     `world_time_ticks % 24000`. Nobody dies: hunger and cold (`needs.zig`) say a word now and then
//!     and do nothing else. A campfire warms whoever it sees, and a roof keeps the cold off.
//!   - **3-Tier Priority Visual Emission & 8-Light Firelight Clustering:** Guaranteed boxes for
//!     wood/food/flags/cairns -> HDR glowing flames -> sparks/steam/towering smoke plumes/breath.
//!
//! Architectural invariant: ZERO mutable module globals, ZERO GPU/C dependencies.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const terrain = @import("terrain.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const needs = @import("needs.zig");
const physics = @import("physics.zig");
const entities_fx = @import("entities_fx.zig");
const wilderness_audio = @import("wilderness_audio.zig");
const trunk_shape = @import("shaders/trunk_shape.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Crc32 = std.hash.Crc32;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const Quat = zm.Quat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const _u32 = zm._u32;
const atan2Rad = zm.atan2Rad;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const dot3 = zm.dot3;
const length3 = zm.length3;
const lerp = zm.lerp;
const pi = zm.pi;
const pow = zm.pow;
const qconj = zm.conjugate;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const rotate = zm.rotate;
const sinRad = zm.sinRad;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const pdq = std.sort.pdq;
const swap = std.mem.swap;
const expectError = std.testing.expectError;
const expectEqualDeep = std.testing.expectEqualDeep;
const expectVecApproxEqAbs = zm.expectVecApproxEqAbs;

fn mixF32(a: f32, b: f32, t: f32) f32 {
    return lerp(a, b, t);
}

/// Safe freeform drop pose computed ahead of the player eye for firewood, food, and stones.
pub const FreeformDropPose = struct {
    world_pos: [3]f64,
    rot: Quat,
    vel: [3]f32,
};

/// Contextual crosshair prompt and whether pressing `[E]` performs a backcountry interaction.
pub const InteractPrompt = struct {
    text: []const u8,
    has_e_action: bool,
};

/// Deferred cellular fire seed queued during `stepFireElements` and inserted after iteration.
const PendingFireSeed = struct {
    wood_id: u32,
    local_pos: [3]f32,
    intensity: f32,
};

/// Fixed upper bounds keeping CPU and physics simulation rock-steady at 60 FPS on WebGPU & Vulkan.
pub const max_live_firewood: usize = 96;
pub const max_dormant_firewood: usize = 512;
pub const max_fire_elements: usize = 192;
pub const max_cooking_bodies: usize = 32;
pub const max_clustered_fire_lights: usize = 8;
pub const max_trail_flags: usize = 512;
pub const max_stone_cairns: usize = 256;
pub const max_traps: usize = 128;
pub const max_bc_particles: usize = 1024;

/// Binary header constants for `backcountry.bin` stored inside `.cubyzsave`. Version 1 was of worlds with blocks of a
/// whole meter.
pub const backcountry_bin_magic: [4]u8 = .{ 'O', 'F', 'T', 'B' };
pub const backcountry_bin_version: u32 = 2;

/// How warm a match makes the wood that it is held to, on the scale of `FirewoodRecord.surface_heat`.
pub const match_heat: f32 = 0.45;

/// A fire that the player has left farther behind than this, in meters, burns down to its coals.
pub const left_fire_radius_m: f64 = 96.0;

/// The forest floor is strewn in cells this wide, in blocks: 32 meters. Each has so many places where something may
/// lie.
const scatter_cell_width: i32 = 32 * voxel.blocks_per_m;
const scatter_sites_per_cell: usize = 8;

/// Three physical firewood tiers balancing quick kindling ignition against long-burning fuel logs.
pub const FirewoodSize = enum(u8) {
    twig = 0,
    branch = 1,
    log = 2,

    /// Sleek rendered half-extents (meters) along local `(X length, Y width, Z height)`.
    pub fn visualHalfExtents(self: FirewoodSize) [3]f32 {
        return switch (self) {
            .twig => .{ 0.270, 0.028, 0.028 },
            .branch => .{ 0.470, 0.048, 0.048 },
            .log => .{ 0.640, 0.078, 0.078 },
        };
    }

    /// Physics collider half-extents guaranteed >= 0.046 m (> 2.25x `penetration_slop`).
    pub fn colliderHalfExtents(self: FirewoodSize) [3]f32 {
        return switch (self) {
            .twig => .{ 0.270, 0.046, 0.046 },
            .branch => .{ 0.470, 0.054, 0.054 },
            .log => .{ 0.640, 0.078, 0.078 },
        };
    }

    /// Total nominal burn duration (seconds) at intensity 1.0 before the stick turns to ash.
    pub fn maxFuelSec(self: FirewoodSize) f32 {
        return switch (self) {
            .twig => 60.0,
            .branch => 195.0,
            .log => 450.0,
        };
    }

    /// Dry surface-heat threshold required for sustained ignition (scaled further by moisture).
    pub fn ignitionThreshold(self: FirewoodSize) f32 {
        return switch (self) {
            .twig => 0.22,
            .branch => 0.65,
            .log => 1.35,
        };
    }

    /// Corresponding `physics.DynamicBodyKind` tag.
    pub fn physKind(self: FirewoodSize) physics.DynamicBodyKind {
        return switch (self) {
            .twig => .firewood_twig,
            .branch => .firewood_branch,
            .log => .firewood_log,
        };
    }

    /// Matching inventory item ID when picked up or dropped.
    pub fn itemId(self: FirewoodSize, bi: items.BuiltInItems) items.ItemId {
        return switch (self) {
            .twig => bi.firewood_twig,
            .branch => bi.firewood_branch,
            .log => bi.firewood_log,
        };
    }

    /// Friendly display label used in contextual hover prompts.
    pub fn displayName(self: FirewoodSize) []const u8 {
        return switch (self) {
            .twig => "Dry Twig",
            .branch => "Medium Branch",
            .log => "Thick Log",
        };
    }
};

/// One persistent piece of firewood in the wilderness, either live in `zimrphysics` or dehydrated.
pub const FirewoodRecord = struct {
    wood_id: u32,
    phys_entity_id: u32,
    size: FirewoodSize,
    world_pos: [3]f64,
    rot: Quat,
    fuel_sec: f32,
    max_fuel_sec: f32,
    moisture: f32,
    surface_heat: f32,
    char_ratio: f32,
    shelter_factor: f32 = 0.0,
    shelter_timer: f32 = 0.0,
    dormant: bool = false,
    /// When spawned from natural chunk deadfall scatter (`scatter_bit < 64`), picking up this
    /// stick marks the corresponding bit in `GatheredScatterMask` so local timber depletes.
    scatter_chunk: [2]i32 = .{ 0, 0 },
    scatter_bit: u8 = 255,
    /// Runtime-only (guest): true after dropping or pushing until this stick settles and reports its rest pose.
    needs_settle_report: bool = false,
};

/// One cellular combustion point anchored in its host `FirewoodRecord`'s body-local space.
/// Storing `local_pos` instead of world coordinates makes flames automatically follow tumbling
/// logs and stay 100% invariant across `256 m` floating-origin rebases.
pub const FireElement = struct {
    active: bool = false,
    wood_id: u32 = 0,
    local_pos: [3]f32 = .{ 0.0, 0.0, 0.0 },
    intensity: f32 = 0.0,
    spread_timer: f32 = 0.0,
    age_sec: f32 = 0.0,
    phase: f32 = 0.0,
};

/// Output of `clusterFireLights`, ready to upload directly into the 8-light dynamic firelight UBO.
pub const ClusteredFireLight = struct {
    local_pos: [3]f32 = .{ 0.0, 0.0, 0.0 },
    radius_m: f32 = 0.0,
    color_rgb: [3]f32 = .{ 1.0, 0.46, 0.14 },
    intensity: f32 = 0.0,
};

/// Wild game meat or fish cooking physically beside a campfire.
pub const CookingFoodKind = enum(u8) {
    rabbit = 0,
    trout = 1,
};

/// Visual and nutritional progression of physical radiant cooking (no UI bars).
pub const CookingStage = enum(u8) {
    raw = 0,
    sizzling = 1,
    cooked = 2,
    charred = 3,
};

/// One physical piece of food dropped near flames to cook via radiant heat.
pub const CookingRecord = struct {
    cook_id: u32,
    phys_entity_id: u32,
    kind: CookingFoodKind,
    world_pos: [3]f64,
    rot: Quat,
    cook_progress: f32 = 0.0,
    steam_timer: f32 = 0.0,
    /// Runtime-only (guest): true after dropping until this piece settles and reports its rest pose.
    needs_settle_report: bool = false,

    pub fn stage(self: CookingRecord) CookingStage {
        if (self.cook_progress >= 1.60) {
            return .charred;
        }
        if (self.cook_progress >= 1.00) {
            return .cooked;
        }
        if (self.cook_progress >= 0.45) {
            return .sizzling;
        }
        return .raw;
    }

    pub fn pickupItemId(self: CookingRecord, bi: items.BuiltInItems) items.ItemId {
        return switch (self.stage()) {
            .raw, .sizzling => switch (self.kind) {
                .rabbit => bi.raw_rabbit,
                .trout => bi.raw_trout,
            },
            .cooked => switch (self.kind) {
                .rabbit => bi.cooked_rabbit,
                .trout => bi.cooked_trout,
            },
            .charred => bi.charred_meat,
        };
    }

    pub fn displayName(self: CookingRecord) []const u8 {
        return switch (self.stage()) {
            .raw => if (self.kind == .rabbit) "Raw Rabbit" else "Raw Brook Trout",
            .sizzling => if (self.kind == .rabbit) "Sizzling Rabbit" else "Sizzling Trout",
            .cooked => if (self.kind == .rabbit) "Cooked Rabbit" else "Cooked Brook Trout",
            .charred => "Charred Meat",
        };
    }
};

/// Four distinct color bands for blazing trails, trap spurs, creek runs, and base camps.
pub const FlagColor = enum(u8) {
    orange = 0,
    yellow = 1,
    blue = 2,
    red = 3,

    pub fn next(self: FlagColor) FlagColor {
        return @fromBackingInt(@intCast((@backingInt(self) + 1) & 3));
    }

    pub fn label(self: FlagColor) []const u8 {
        return switch (self) {
            .orange => "Orange",
            .yellow => "Yellow",
            .blue => "Blue",
            .red => "Red",
        };
    }

    pub fn rgb(self: FlagColor) [3]f32 {
        return switch (self) {
            .orange => .{ 0.98, 0.46, 0.08 },
            .yellow => .{ 0.96, 0.86, 0.16 },
            .blue => .{ 0.22, 0.64, 0.98 },
            .red => .{ 0.92, 0.18, 0.18 },
        };
    }
};

/// One cloth trail flag tied around a tree trunk (`oak_log`, `spruce_log`, `birch_log`), its knot on one side of it.
pub const TrailFlag = struct {
    id: u32,
    /// The trunk where the flag is: one block high, and as wide as the trunk is there.
    trunk: voxel.BlockBox,
    face: voxel.Neighbor,
    color: FlagColor,
    placed_day: u16 = 0,
    owner_peer_id: u32 = 0,

    /// How far the trunk reaches from its middle along x and along y, in meters.
    fn trunkReach(self: TrailFlag) [2]f32 {
        return .{
            0.5 * voxel.block_m * _f32(self.trunk.high[0] - self.trunk.low[0] + 1),
            0.5 * voxel.block_m * _f32(self.trunk.high[1] - self.trunk.low[1] + 1),
        };
    }
};

/// The least a flag's tail stands off the trunk, and how much more the wind swings it, in radians.
const tail_least_lift: f32 = 0.12;
const tail_most_swing: f32 = 0.42;

/// One of the two tails of a trail flag's knot.
const FlagTail = enum {
    long,
    short,

    const Shape = struct {
        half_length_m: f32,
        half_width_m: f32,
        /// How far it hangs to one side of the knot.
        aside_m: f32,
    };

    fn shape(tail: FlagTail) Shape {
        return switch (tail) {
            .long => .{ .half_length_m = 0.19, .half_width_m = 0.034, .aside_m = -0.042 },
            .short => .{ .half_length_m = 0.14, .half_width_m = 0.028, .aside_m = 0.040 },
        };
    }

    /// Where the wind has it now, from -1 to 1.
    fn flutterAt(tail: FlagTail, seconds: f32, wind_speed: f32, phase: f32) f32 {
        return switch (tail) {
            .long => sinRad(seconds * (2.5 + 4.0 * wind_speed) + phase),
            .short => sinRad(seconds * (3.1 + 4.5 * wind_speed) + phase + 1.2),
        };
    }
};

/// One stacked alpine stone cairn (1..5 tapered stones) marking treeless ridges and mountain passes.
pub const StoneCairn = struct {
    id: u32,
    base_block: [3]i32,
    stone_count: u8 = 1,
    owner_peer_id: u32 = 0,
};

/// Spring-damped magnetic needle tracking world North (`+Y`) relative to camera yaw.
pub const CompassNeedleState = struct {
    needle_yaw: f32 = 0.0,
    needle_vel: f32 = 0.0,

    /// Step the spring-damper toward `camera_yaw_rad` (shortest angular arc) so pivoting around a
    /// mountain ridge swings the needle organically and settles smoothly.
    pub fn step(self: *CompassNeedleState, camera_yaw_rad: f32, dt: f32) void {
        const two_pi: f32 = 2.0 * pi;
        var err: f32 = @mod(camera_yaw_rad - self.needle_yaw + pi, two_pi);
        if (err < 0.0) {
            err += two_pi;
        }
        err -= pi;

        const stiffness: f32 = 48.0;
        const damping: f32 = 7.5;
        const clamped_dt: f32 = clamp(dt, 0.0, 0.05);
        const accel: f32 = stiffness * err - damping * self.needle_vel;
        self.needle_vel += accel * clamped_dt;
        self.needle_yaw += self.needle_vel * clamped_dt;
    }
};

/// Evaluated asymmetric 20-minute day/night cycle (`15 min` day + `5 min` night on 24,000 ticks).
pub const BackcountryClock = struct {
    ticks_in_day: u32,
    day_number: u32,
    phase_label: []const u8,
    is_night: bool,
    /// Mapped `[0, 1]` phase passed to `renderer.evaluateAtmosphere` so sunrise lands at tick `0`,
    /// noon at tick `9000`, golden sunset `15600..18000`, and starlit night `18000..24000`.
    render_day_phase: f32,
};

/// Map monotonic `world_time_ticks` (at 20 TPS -> `24,000` ticks = exact `20.0` real minutes)
/// into our asymmetric 15-minute day / 5-minute night cycle while keeping `/time <ticks>` intact.
pub fn evaluateBackcountryClock(world_time_ticks: u64) BackcountryClock {
    const ticks_in_day: u32 = @intCast(world_time_ticks % 24000);
    const day_number: u32 = @intCast(world_time_ticks / 24000);
    const t_f: f32 = _f32(ticks_in_day);

    var phase_label: []const u8 = "Day";
    var is_night: bool = false;
    var render_phase: f32 = 0.5;

    if (ticks_in_day < 1800) {
        phase_label = "Dawn";
        const u: f32 = t_f / 1800.0;
        render_phase = mixF32(0.24, 0.30, u);
    } else if (ticks_in_day < 15600) {
        phase_label = "Day";
        const u: f32 = (t_f - 1800.0) / 13800.0;
        render_phase = mixF32(0.30, 0.70, u);
    } else if (ticks_in_day < 18000) {
        phase_label = "Golden Hour";
        const u: f32 = (t_f - 15600.0) / 2400.0;
        render_phase = mixF32(0.70, 0.76, u);
    } else {
        phase_label = "Night";
        is_night = true;
        const u: f32 = (t_f - 18000.0) / 6000.0;
        const unwrapped: f32 = mixF32(0.76, 1.24, u);
        render_phase = if (unwrapped >= 1.0) unwrapped - 1.0 else unwrapped;
    }

    return .{
        .ticks_in_day = ticks_in_day,
        .day_number = day_number,
        .phase_label = phase_label,
        .is_night = is_night,
        .render_day_phase = render_phase,
    };
}

/// A vector that points at the sun at `render_day_phase`, of any length: it rises at 0.25, is highest at 0.5 and sets
/// at 0.75. The moon stands opposite.
/// Called by `renderer.evaluateAtmosphere`.
pub fn towardSun(render_day_phase: f32) Vec3 {
    const angle_rad: f32 = (render_day_phase - 0.25) * 2.0 * pi;
    return .{ cosRad(angle_rad) * 0.85, 0.38, sinRad(angle_rad) };
}

/// What the game knows of the hiker besides their body. Nothing in here slows or hurts them: nobody dies in this game.
pub const PlayerVitals = struct {
    /// Hunger and cold. Only the HUD's two lines and the save ask for them.
    needs: needs.Needs = .{},
    /// How much the fires close by warm the hiker, 0 to 1, without jumps. The light on their hands, the glow at the
    /// picture's rim and the eye's exposure go by it.
    fire_warmth: f32 = 0.0,
    /// The same as of the last look, `since_look_s` seconds ago.
    raw_fire_warmth: f32 = 0.0,
    since_look_s: f32 = 0.0,
    breath_timer: f32 = 0.0,
    days_survived: u32 = 0,
    distance_hiked_m: f64 = 0.0,
    last_camp_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    last_player_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    has_prev_pos: bool = false,
};

/// Passive trapping kinds (zero hunting/fishing - pure backcountry passive trapcraft).
pub const TrapKind = enum(u8) {
    rabbit_snare = 0,
    fish_trap = 1,
};

pub const TrapState = enum(u8) {
    set = 0,
    caught = 1,
    sprung_empty = 2,
};

/// Persistent passive trap evaluated lazily from world clock timestamps regardless of chunk residency.
pub const TrapEntry = struct {
    id: u32,
    kind: TrapKind,
    world_pos: [3]i32,
    facing_yaw: f32,
    state: TrapState = .set,
    habitat_score: f32 = 0.65,
    placed_time_sec: f64 = 0.0,
    next_eval_time_sec: f64 = 150.0,
    owner_peer_id: u32 = 0,
};

/// `64x64 m` valley wildlife yield state encouraging natural ~2-day nomadic camp migrations.
pub const EcoCellState = struct {
    yield_factor: f32 = 1.0,
    last_update_sec: f64 = 0.0,
};

/// Four natural alpine backcountry weather regimes cycling smoothly without abrupt cuts.
pub const WeatherKind = enum(u8) {
    bluebird = 0,
    valley_mist = 1,
    mountain_rain = 2,
    alpine_snow = 3,

    pub fn label(self: WeatherKind) []const u8 {
        return switch (self) {
            .bluebird => "Clear",
            .valley_mist => "Mist",
            .mountain_rain => "Rain",
            .alpine_snow => "Snow",
        };
    }

    pub fn precipTarget(self: WeatherKind) f32 {
        return switch (self) {
            .bluebird => 0.0,
            .valley_mist => 0.0,
            .mountain_rain => 0.82,
            .alpine_snow => 0.72,
        };
    }

    pub fn windTarget(self: WeatherKind) f32 {
        return switch (self) {
            .bluebird => 0.30,
            .valley_mist => 0.22,
            .mountain_rain => 0.78,
            .alpine_snow => 0.92,
        };
    }

    pub fn mistTarget(self: WeatherKind) f32 {
        return switch (self) {
            .bluebird => 0.0,
            .valley_mist => 0.75,
            .mountain_rain => 0.45,
            .alpine_snow => 0.55,
        };
    }
};

pub const WeatherState = struct {
    kind: WeatherKind = .bluebird,
    target_kind: WeatherKind = .bluebird,
    transition_t: f32 = 0.0,
    next_change_sec: f32 = 260.0,
    snow_intensity: f32 = 0.0,
    mist_intensity: f32 = 0.0,
    wind_angle_rad: f32 = 0.55,
};

/// Convert world tick count (`20 TPS`, `24000` ticks = 20 real minutes) into world seconds.
pub fn worldTimeSec(world_time_ticks: u64) f64 {
    return _f64(world_time_ticks) / 20.0;
}

/// Lightweight particle pool for HDR sparks, steam, towering smoke, cold breath, rain, and snow.
pub const BackcountryParticleKind = enum(u8) {
    spark = 0,
    steam = 1,
    smoke = 2,
    breath = 3,
    rain = 4,
    snow = 5,
};

pub const BackcountryParticle = struct {
    kind: BackcountryParticleKind,
    world_pos: [3]f64,
    vel: [3]f32,
    age: f32 = 0.0,
    max_age: f32 = 1.0,
    size: f32 = 0.04,
};

/// How a puff of smoke, steam or breath looks at its age.
const Puff = struct {
    /// Half as wide as the puff, in meters.
    half_m: f32,
    /// How much of what lies behind it is hidden, from 0 to 1.
    cover: f32,
    color: [3]f32,

    /// Null for a particle that nobody sees through.
    fn of(particle: BackcountryParticle) ?Puff {
        const age: f32 = clamp01(particle.age / @max(particle.max_age, 0.01));
        return switch (particle.kind) {
            // It leaves the flames unseen, so that they stay in sight, is thickest a little above them, and gets
            // thinner and lighter the wider it spreads. At its end nothing is left that could go out.
            .smoke => .{
                .half_m = particle.size * (1.0 + 5.0 * age),
                .cover = 0.36 * clamp01(particle.age / 0.8) * (1.0 - age),
                .color = @splat(0.32 + 0.26 * age),
            },
            .steam => .{
                .half_m = particle.size * (0.7 + 0.9 * age),
                .cover = 0.55 * (1.0 - age),
                .color = .{ 0.88, 0.90, 0.94 },
            },
            .breath => .{
                .half_m = particle.size * (0.6 + 1.2 * age),
                .cover = 0.45 * (1.0 - age),
                .color = .{ 0.86, 0.92, 0.98 },
            },
            .spark, .rain, .snow => null,
        };
    }
};

/// How far the middle of a box is from the eye, in meters.
fn metersTo(eye: Vec3, box: entities_fx.OrientedBoxInstance) f32 {
    const middle: Vec3 = .{ box.center_pad[0], box.center_pad[1], box.center_pad[2] };
    return zm.distance(eye, middle);
}

fn isFartherFrom(
    eye: Vec3,
    a: entities_fx.OrientedBoxInstance,
    b: entities_fx.OrientedBoxInstance,
) bool {
    return metersTo(eye, a) > metersTo(eye, b);
}

/// Result of attempting to strike a match on a raycasted firewood body.
pub const MatchIgniteResult = enum(u8) {
    missed,
    ignited,
    fizzled_wet_or_thick,
    no_wood_record,
};

/// Result of pressing `E` to interact with a backcountry object in front of the crosshair.
pub const InteractOutcome = union(enum) {
    none,
    picked_up_item: struct {
        item_id: items.ItemId,
        count: u16,
        label: []const u8,
    },
    collected_trap_catch: struct {
        kind: TrapKind,
        item_id: items.ItemId,
        label: []const u8,
    },
    reset_trap: TrapKind,
    too_hot_to_pickup,
    inventory_full,
};

/// A trap as the player found it who emptied it, set it again or took it up.
pub const TrapFound = struct {
    world_pos: [3]i32,
    state: TrapState,
};

/// A trail flag that was untied, by its trunk and the side of it that the knot was on.
pub const FlagUntied = struct {
    trunk_low: [3]i32,
    face: voxel.Neighbor,
};

/// Result of attempting to tie a trail flag onto a tree trunk or fence post.
pub const PlaceFlagOutcome = enum(u8) {
    none = 0,
    placed = 1,
    recolored = 2,
};

/// What a player took out of the world with their hands, or did to a trap, as every other game in the same world finds
/// it (`BackcountryState.takeOut`).
pub const Taken = union(enum) {
    wood: FirewoodRecord,
    /// The food's `cook_id`.
    food: u32,
    trap: TrapFound,
    flag: FlagUntied,
    /// P2P `net_id` of a player-dropped hearth stone.
    stone: u32,
};

/// A place on a piece of wood: which one of `BackcountryState.firewoods`, and where on it, in the wood's own frame.
pub const WoodPoint = struct {
    index: usize,
    local: [3]f32,
};

/// Deterministic fast hash for scatter placement and flicker phase offsets.
fn hashU64(seed_in: u64) u64 {
    var x: u64 = seed_in +% 0x9E37_79B9_7F4A_7C15;
    x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
    return x ^ (x >> 31);
}

fn hashUnitF32(seed_in: u64) f32 {
    const bits: u32 = @truncate(hashU64(seed_in) >> 40);
    return _f32(bits) / 16777215.0;
}

/// Check whether `block_type` is one of the natural tree trunks (or fence post) that can hold flags.
pub fn isFlagHostBlock(blocks: *const voxel.BlockRegistry, block_type: u16) bool {
    return blocks.built_ins.isTrunk(block_type) or block_type == blocks.built_ins.oak_fence;
}

/// The trunk that `block` belongs to, at its height. A fence post is one block wide, whatever stands beside it.
fn trunkAround(world: *const world_sim.ServerWorld, block: [3]i32) voxel.BlockBox {
    var trunk: voxel.BlockBox = .{ .low = block, .high = block };
    const middle: voxel.Block = world.getLoadedBlock(block[0], block[1], block[2]) orelse return trunk;
    if (middle.typ == world.block_registry.built_ins.oak_fence) {
        return trunk;
    }
    // A trunk is two blocks wide at most. Of a pole of three, as somebody may build one, no block is more than two
    // steps aside from another. From block to block, since a second trunk may stand close by.
    const reach: usize = 2;
    const side: usize = 2 * reach + 1;
    var is_found: [side][side]bool = @splat(@splat(false));
    is_found[reach][reach] = true;
    for (0..2 * reach) |_| {
        for (0..side) |x| {
            for (0..side) |y| {
                const is_beside: bool = (x > 0 and is_found[x - 1][y]) or
                    (x + 1 < side and is_found[x + 1][y]) or
                    (y > 0 and is_found[x][y - 1]) or
                    (y + 1 < side and is_found[x][y + 1]);
                if (is_found[x][y] or !is_beside) {
                    continue;
                }
                const at: [2]i32 = .{ block[0] + _i32(x) - _i32(reach), block[1] + _i32(y) - _i32(reach) };
                const found: voxel.Block = world.getLoadedBlock(at[0], at[1], block[2]) orelse continue;
                if (found.typ != middle.typ) {
                    continue;
                }
                is_found[x][y] = true;
                for (at, trunk.low[0..2], trunk.high[0..2]) |place, *low, *high| {
                    low.* = @min(low.*, place);
                    high.* = @max(high.*, place);
                }
            }
        }
    }
    return trunk;
}

/// Closest point on a finite 3D line segment `[seg_a, seg_b]` to `point`.
fn closestPointOnSegment(seg_a: Vec, seg_b: Vec, point: Vec) Vec {
    const ab: Vec = seg_b - seg_a;
    const ab_len_sq: f32 = dot3(ab, ab);
    if (ab_len_sq < 1.0e-8) {
        return seg_a;
    }
    const t: f32 = clamp01(dot3(point - seg_a, ab) / ab_len_sq);
    return seg_a + ab * splat(t);
}

/// Look 10 meters straight up (`+Z`) from `world_pos` to detect rocky cliff overhangs or spruce
/// canopies that shield campfires (and hikers!) from rain and Alpine wind.
pub fn computeOverheadShelter(world: *const world_sim.ServerWorld, world_pos: [3]f64) f32 {
    const place: [3]i32 = voxel.blockAt(world_pos);
    var dz: i32 = 1;
    while (dz <= 10 * voxel.blocks_per_m) : (dz += 1) {
        const blk: voxel.Block = world.getLoadedBlock(place[0], place[1], place[2] + dz) orelse continue;
        if (blk.isAir()) {
            continue;
        }
        const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
        if (spec.collides and !spec.is_fluid) {
            return if (spec.transparent) 0.55 else 0.85;
        }
    }
    return 0.0;
}

/// Whether snow lies under the feet of the player whose middle is at `player_m`, or two meters farther down: a jump
/// takes nobody out of it.
fn isOnSnow(world: *const world_sim.ServerWorld, player_m: [3]f64) bool {
    const under: [3]i32 = voxel.blockAt(.{
        player_m[0],
        player_m[1],
        player_m[2] - entities_fx.player_middle_m - 0.05,
    });
    const layer: i32 = entities_fx.findGroundBlock(world, under, 2 * voxel.blocks_per_m + 1) orelse return false;
    const ground: voxel.Block = world.getLoadedBlock(under[0], under[1], layer) orelse return false;
    return ground.typ == world.block_registry.built_ins.snow;
}

/// Cheap voxel line-of-sight ray from a flame to the player's chest so a fire tucked behind a solid
/// stone cliff does not warm you through rock. Two looks a block, so that it misses no wall.
pub fn hasFireLineOfSight(
    world: *const world_sim.ServerWorld,
    from_world: [3]f64,
    to_world: [3]f64,
) bool {
    const way: [3]f64 = .{
        to_world[0] - from_world[0],
        to_world[1] - from_world[1],
        to_world[2] - from_world[2],
    };
    const way_m: f64 = @sqrt(way[0] * way[0] + way[1] * way[1] + way[2] * way[2]);
    const steps: usize = @ceil(way_m * 2.0 * voxel.blocks_per_m);
    for (1..@max(steps, 1)) |step_i| {
        const t: f64 = _f64(step_i) / _f64(steps);
        const block: [3]i32 = voxel.blockAt(.{
            from_world[0] + way[0] * t,
            from_world[1] + way[1] * t,
            from_world[2] + way[2] * t,
        });
        const blk: voxel.Block = world.getLoadedBlock(block[0], block[1], block[2]) orelse continue;
        if (blk.isAir()) {
            continue;
        }
        const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
        if (spec.collides and !spec.transparent and !spec.is_fluid) {
            return false;
        }
    }
    return true;
}

/// Whether a fire at `fire_m` is too far from the player at `player_m` to be theirs any more.
fn isLeftBehind(fire_m: [3]f64, player_m: [3]f64) bool {
    const aside: [2]f64 = .{ fire_m[0] - player_m[0], fire_m[1] - player_m[1] };
    return aside[0] * aside[0] + aside[1] * aside[1] > left_fire_radius_m * left_fire_radius_m;
}

/// Takes a piece of wood out of the physics. What lies on it is woken first: it would stay hanging in the air.
fn removeWoodBody(phys_world: *physics.VoxelPhysicsWorld, wood: FirewoodRecord) void {
    if (wood.phys_entity_id == 0) {
        return;
    }
    phys_world.wakeDynamicBodiesNear(phys_world.worldToLocal(wood.world_pos), 1.5);
    _ = phys_world.removeDynamicBodyById(wood.phys_entity_id);
}

/// Gives food that has none a body in the physics.
fn spawnFoodBody(
    phys_world: *physics.VoxelPhysicsWorld,
    item_registry: *const items.ItemRegistry,
    food: *CookingRecord,
) void {
    const item_id: items.ItemId = if (food.kind == .rabbit)
        item_registry.built_ins.raw_rabbit
    else
        item_registry.built_ins.raw_trout;
    if (phys_world.spawnCookingFoodBody(food.world_pos, food.rot, @splat(0.0), item_id)) |entity_id| {
        food.phys_entity_id = entity_id;
    } else |err| {
        std.log.warn("cubyz food without a body: {s}", .{@errorName(err)});
    }
}

/// Root zero-global state for *Outfirst Trails* survival, physics fire, cooking, trailcraft, and
/// compass navigation. Owned explicitly by `ClientApp.AppState` (and instantiated directly in tests).
pub const BackcountryState = struct {
    allocator: Allocator,
    world_seed: u64 = 0,
    firewoods: ArrayList(FirewoodRecord) = .empty,
    fire_elements: [max_fire_elements]FireElement = @splat(.{}),
    cooking_bodies: ArrayList(CookingRecord) = .empty,
    trail_flags: ArrayList(TrailFlag) = .empty,
    stone_cairns: ArrayList(StoneCairn) = .empty,
    traps: ArrayList(TrapEntry) = .empty,
    eco_cells: std.hash_map.Auto([2]i32, EcoCellState) = .empty,
    particles: ArrayList(BackcountryParticle) = .empty,
    gathered_scatter: std.hash_map.Auto([2]i32, u64) = .empty,
    populated_scatter_chunks: std.hash_map.Auto([2]i32, void) = .empty,

    /// Whether this is a guest's game: then the host's decides what becomes of wood, food and traps, and tells of it
    /// twice a second (`followHost`). `ClientApp` says so before each step.
    is_guest: bool = false,
    /// Where the other players are, in meters. A fire that one of them sits by is not left behind, and a trap close to
    /// one of them catches nothing. `ClientApp` says so before each step.
    others_m: [entities_fx.max_remote_hikers][3]f64 = @splat(@splat(0.0)),
    other_count: usize = 0,

    vitals: PlayerVitals = .{},
    compass: CompassNeedleState = .{},
    weather: WeatherState = .{},
    active_flag_color: FlagColor = .orange,
    drop_lengthwise: bool = false,
    match_flare_timer: f32 = 0.0,
    bow_drill_progress: f32 = 0.0,
    bow_drill_target_wood_id: u32 = 0,
    held_cook_progress: f32 = 0.0,
    held_cook_item_id: items.ItemId = 0,
    held_cook_completions: u32 = 0,

    // Environmental state driven continuously by `stepWeather`.
    rain_intensity: f32 = 0.0,
    wind_dir_xy: [2]f32 = .{ 0.85, 0.52 },
    wind_speed: f32 = 0.35,

    next_wood_id: u32 = 1,
    next_cook_id: u32 = 1,
    next_flag_id: u32 = 1,
    next_cairn_id: u32 = 1,
    next_trap_id: u32 = 1,

    fire_step_accum: f32 = 0.0,
    stasis_accum: f32 = 0.0,
    smoke_accum: f32 = 0.0,
    trap_eval_accum: f32 = 0.0,
    weather_particle_accum: f32 = 0.0,
    sim_time_sec: f32 = 0.0,
    rng_state: u64 = 0x0F7A_1151_2026,
    burnout_events_total: u64 = 0,

    /// Create a fresh empty `BackcountryState` for a world seed.
    pub fn init(allocator: Allocator, world_seed: u64) BackcountryState {
        return .{
            .allocator = allocator,
            .world_seed = world_seed,
            .rng_state = hashU64(world_seed ^ 0x51A7_E993),
        };
    }

    /// Release all dynamic containers owned by `BackcountryState`.
    pub fn deinit(self: *BackcountryState) void {
        self.firewoods.deinit(self.allocator);
        self.cooking_bodies.deinit(self.allocator);
        self.trail_flags.deinit(self.allocator);
        self.stone_cairns.deinit(self.allocator);
        self.traps.deinit(self.allocator);
        self.eco_cells.deinit(self.allocator);
        self.particles.deinit(self.allocator);
        self.gathered_scatter.deinit(self.allocator);
        self.populated_scatter_chunks.deinit(self.allocator);
    }

    /// Reset all world-specific backcountry entities when leaving or relaunching a world.
    pub fn resetForWorld(
        self: *BackcountryState,
        world_seed: u64,
        spawn_pos: [3]f64,
    ) void {
        self.world_seed = world_seed;
        self.firewoods.clearRetainingCapacity();
        self.fire_elements = @splat(.{});
        self.cooking_bodies.clearRetainingCapacity();
        self.trail_flags.clearRetainingCapacity();
        self.stone_cairns.clearRetainingCapacity();
        self.traps.clearRetainingCapacity();
        self.eco_cells.clearRetainingCapacity();
        self.particles.clearRetainingCapacity();
        self.gathered_scatter.clearRetainingCapacity();
        self.populated_scatter_chunks.clearRetainingCapacity();
        self.is_guest = false;
        self.other_count = 0;
        self.vitals = .{
            .last_camp_pos = spawn_pos,
            .last_player_pos = spawn_pos,
            .has_prev_pos = true,
        };
        self.compass = .{};
        self.weather = .{};
        self.rain_intensity = 0.0;
        self.wind_dir_xy = .{ 0.85, 0.52 };
        self.wind_speed = 0.35;
        self.active_flag_color = .orange;
        self.drop_lengthwise = false;
        self.match_flare_timer = 0.0;
        self.bow_drill_progress = 0.0;
        self.bow_drill_target_wood_id = 0;
        self.held_cook_progress = 0.0;
        self.held_cook_item_id = 0;
        self.next_wood_id = 1;
        self.next_cook_id = 1;
        self.next_flag_id = 1;
        self.next_cairn_id = 1;
        self.next_trap_id = 1;
        self.fire_step_accum = 0.0;
        self.stasis_accum = 0.0;
        self.smoke_accum = 0.0;
        self.trap_eval_accum = 0.0;
        self.weather_particle_accum = 0.0;
        self.sim_time_sec = 0.0;
        self.rng_state = hashU64(world_seed ^ 0x51A7_E993);
        self.burnout_events_total = 0;
    }

    fn nextRand01(self: *BackcountryState) f32 {
        self.rng_state = hashU64(self.rng_state +% 1);
        const bits: u32 = @truncate(self.rng_state >> 40);
        return _f32(bits) / 16777215.0;
    }

    /// Count how many firewood pieces are currently simulated in `zimrphysics`.
    pub fn liveFirewoodCount(self: *const BackcountryState) usize {
        var count: usize = 0;
        for (self.firewoods.items) |wood| {
            if (!wood.dormant and wood.phys_entity_id != 0) {
                count += 1;
            }
        }
        return count;
    }

    /// Count active cellular `FireElement`s across the entire world.
    pub fn activeFireElementCount(self: *const BackcountryState) usize {
        var count: usize = 0;
        for (self.fire_elements) |elem| {
            if (elem.active) {
                count += 1;
            }
        }
        return count;
    }

    /// Find a firewood record by its persistent `wood_id`.
    pub fn findWoodById(self: *BackcountryState, wood_id: u32) ?*FirewoodRecord {
        for (self.firewoods.items) |*wood| {
            if (wood.wood_id == wood_id) {
                return wood;
            }
        }
        return null;
    }

    /// Const lookup of a firewood record by persistent `wood_id`.
    pub fn findWoodByIdConst(self: *const BackcountryState, wood_id: u32) ?*const FirewoodRecord {
        for (self.firewoods.items) |*wood| {
            if (wood.wood_id == wood_id) {
                return wood;
            }
        }
        return null;
    }

    /// The piece of wood here that is the same as `other`, of another game in this world: it has the same number, or it
    /// was strewn at the same site, where every game puts down its own at first.
    fn findSameWood(self: *const BackcountryState, other: FirewoodRecord) ?usize {
        for (self.firewoods.items, 0..) |wood, index| {
            const is_from_same_site: bool = wood.scatter_bit < 64 and wood.scatter_bit == other.scatter_bit and
                eql(i32, &wood.scatter_chunk, &other.scatter_chunk);
            if (wood.wood_id == other.wood_id or is_from_same_site) {
                return index;
            }
        }
        return null;
    }

    /// Find the index of the food with the number `cook_id`.
    fn findFoodIndexById(self: *const BackcountryState, cook_id: u32) ?usize {
        for (self.cooking_bodies.items, 0..) |food, index| {
            if (food.cook_id == cook_id) {
                return index;
            }
        }
        return null;
    }

    /// The number that wood `wood_id` has once all wood is numbered from `first` on. 0 where there is no such wood.
    fn numberCountedFrom(self: *const BackcountryState, first: u32, wood_id: u32) u32 {
        for (self.firewoods.items, 0..) |wood, index| {
            if (wood.wood_id == wood_id) {
                return first + _u32(index);
            }
        }
        return 0;
    }

    /// Numbers all wood and food from `first` on, and what comes later after it. In one world no two games may give the
    /// same number: a host counts from 1, and gives each guest a number of its own to begin with.
    pub fn numberThingsFrom(self: *BackcountryState, first: u32) void {
        for (&self.fire_elements) |*elem| {
            elem.wood_id = self.numberCountedFrom(first, elem.wood_id);
            elem.active = elem.active and elem.wood_id != 0;
        }
        self.bow_drill_target_wood_id = self.numberCountedFrom(first, self.bow_drill_target_wood_id);
        for (self.firewoods.items, 0..) |*wood, index| {
            wood.wood_id = first + _u32(index);
        }
        for (self.cooking_bodies.items, 0..) |*food, index| {
            food.cook_id = first + _u32(index);
        }
        self.next_wood_id = first + _u32(self.firewoods.items.len);
        self.next_cook_id = first + _u32(self.cooking_bodies.items.len);
    }

    /// Find the index of a live firewood record by its `VoxelPhysicsWorld` entity ID.
    pub fn findWoodIndexByPhysId(self: *const BackcountryState, phys_entity_id: u32) ?usize {
        if (phys_entity_id == 0) {
            return null;
        }
        for (self.firewoods.items, 0..) |wood, idx| {
            if (!wood.dormant and wood.phys_entity_id == phys_entity_id) {
                return idx;
            }
        }
        return null;
    }

    /// Find the index of a live cooking food body by its `VoxelPhysicsWorld` entity ID.
    pub fn findCookingIndexByPhysId(self: *const BackcountryState, phys_entity_id: u32) ?usize {
        if (phys_entity_id == 0) {
            return null;
        }
        for (self.cooking_bodies.items, 0..) |rec, idx| {
            if (rec.phys_entity_id == phys_entity_id) {
                return idx;
            }
        }
        return null;
    }

    /// True if any active flame (`intensity > 0.15`) is currently burning on `wood_id`.
    pub fn isWoodTooHotToPickup(self: *const BackcountryState, wood_id: u32) bool {
        for (self.fire_elements) |elem| {
            if (elem.active and elem.wood_id == wood_id and elem.intensity > 0.15) {
                return true;
            }
        }
        return false;
    }

    /// Compute the exact world-space position of `elem` from its host wood's live physics pose
    /// (or dormant world pose), guaranteeing automatic invariance across floating-origin rebases.
    pub fn fireElementWorldPos(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        elem: FireElement,
    ) ?[3]f64 {
        const wood: *const FirewoodRecord = self.findWoodByIdConst(elem.wood_id) orelse return null;
        if (!wood.dormant and wood.phys_entity_id != 0) {
            if (phys_world.findDynamicBodyPose(wood.phys_entity_id)) |pose| {
                const offset: Vec = rotate(pose.rot, vec(elem.local_pos[0], elem.local_pos[1], elem.local_pos[2]));
                return .{
                    pose.world_pos[0] + _f64(offset[0]),
                    pose.world_pos[1] + _f64(offset[1]),
                    pose.world_pos[2] + _f64(offset[2]),
                };
            }
        }
        const offset: Vec = rotate(wood.rot, vec(elem.local_pos[0], elem.local_pos[1], elem.local_pos[2]));
        return .{
            wood.world_pos[0] + _f64(offset[0]),
            wood.world_pos[1] + _f64(offset[1]),
            wood.world_pos[2] + _f64(offset[2]),
        };
    }

    /// Push one lightweight particle, dropping gracefully if the cap is reached.
    pub fn emitParticle(self: *BackcountryState, particle: BackcountryParticle) void {
        if (self.particles.items.len >= max_bc_particles) {
            return;
        }
        self.particles.append(self.allocator, particle) catch |err| {
            std.log.warn("cubyz backcountry emitParticle failed: {s}", .{@errorName(err)});
        };
    }

    /// Spawn a burst of glowing HDR ember sparks at `world_pos`.
    pub fn emitSparkBurst(
        self: *BackcountryState,
        world_pos: [3]f64,
        count: usize,
        speed_scale: f32,
    ) void {
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const vx: f32 = (self.nextRand01() - 0.5) * 1.6 * speed_scale;
            const vy: f32 = (self.nextRand01() - 0.5) * 1.6 * speed_scale;
            const vz: f32 = (0.7 + self.nextRand01() * 1.8) * speed_scale;
            self.emitParticle(.{
                .kind = .spark,
                .world_pos = world_pos,
                .vel = .{ vx, vy, vz },
                .max_age = 0.35 + self.nextRand01() * 0.55,
                .size = 0.016 + self.nextRand01() * 0.014,
            });
        }
    }

    /// Spawn a live physical firewood rigid body into both `BackcountryState` and `VoxelPhysicsWorld`.
    pub fn spawnFirewood(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        size: FirewoodSize,
        world_pos: [3]f64,
        rot: Quat,
        lin_vel: [3]f32,
        initial_moisture: f32,
        scatter_chunk: [2]i32,
        scatter_bit: u8,
    ) !u32 {
        const wood_id: u32 = self.next_wood_id;
        const has_room: bool = try self.spawnFirewoodAs(
            wood_id,
            phys_world,
            item_registry,
            size,
            world_pos,
            rot,
            lin_vel,
            initial_moisture,
            scatter_chunk,
            scatter_bit,
        );
        if (!has_room) {
            return 0;
        }
        self.next_wood_id += 1;
        return wood_id;
    }

    /// Squared Euclidean distance in meters between two world points.
    fn distSqF64(a: [3]f64, b: [3]f64) f64 {
        const dx: f64 = a[0] - b[0];
        const dy: f64 = a[1] - b[1];
        const dz: f64 = a[2] - b[2];
        return dx * dx + dy * dy + dz * dz;
    }

    /// Dehydrate the farthest live unlit firewood piece from `focus_pos`, preferring natural forest
    /// deadfall (`scatter_bit < 64`) over player-dropped camp wood. When `min_dist_sq_opt` is given,
    /// only displaces a victim strictly farther than that threshold (unless `prefer_over_scatter` is
    /// true and the victim is natural scatter). Returns whether one live physics slot was freed.
    fn dehydrateFarthestLiveWood(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        focus_pos: [3]f64,
        prefer_over_scatter: bool,
        min_dist_sq_opt: ?f64,
    ) bool {
        var best_scatter_idx: ?usize = null;
        var best_scatter_d2: f64 = -1.0;
        var best_camp_idx: ?usize = null;
        var best_camp_d2: f64 = -1.0;
        for (self.firewoods.items, 0..) |w, idx| {
            if (w.dormant or w.phys_entity_id == 0 or self.isWoodTooHotToPickup(w.wood_id)) {
                continue;
            }
            const d2: f64 = distSqF64(w.world_pos, focus_pos);
            if (w.scatter_bit < 64) {
                if (d2 > best_scatter_d2) {
                    best_scatter_d2 = d2;
                    best_scatter_idx = idx;
                }
            } else if (d2 > best_camp_d2) {
                best_camp_d2 = d2;
                best_camp_idx = idx;
            }
        }
        const victim_idx: usize = if (best_scatter_idx) |idx| blk: {
            if (!prefer_over_scatter) {
                if (min_dist_sq_opt) |min_d2| {
                    if (best_scatter_d2 <= min_d2) {
                        return false;
                    }
                }
            }
            break :blk idx;
        } else if (best_camp_idx) |idx| blk: {
            if (min_dist_sq_opt) |min_d2| {
                if (best_camp_d2 <= min_d2) {
                    return false;
                }
            }
            break :blk idx;
        } else return false;

        const victim: *FirewoodRecord = &self.firewoods.items[victim_idx];
        if (phys_world.findDynamicBodyPose(victim.phys_entity_id)) |pose| {
            victim.world_pos = pose.world_pos;
            victim.rot = pose.rot;
        }
        _ = phys_world.removeDynamicBodyById(victim.phys_entity_id);
        victim.phys_entity_id = 0;
        victim.dormant = true;
        return true;
    }

    /// The same for wood that has its number already, from another player's game. Returns whether there is room.
    pub fn spawnFirewoodAs(
        self: *BackcountryState,
        wood_id: u32,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        size: FirewoodSize,
        world_pos: [3]f64,
        rot: Quat,
        lin_vel: [3]f32,
        initial_moisture: f32,
        scatter_chunk: [2]i32,
        scatter_bit: u8,
    ) !bool {
        if (self.findWoodByIdConst(wood_id) != null) {
            return true;
        }
        const player_pos: [3]f64 = phys_world.worldPositionF64();
        if (self.firewoods.items.len >= max_dormant_firewood) {
            // Recycle the farthest dormant unlit stick (preferring forest scatter over camp wood).
            var best_scatter_idx: ?usize = null;
            var best_scatter_d2: f64 = -1.0;
            var best_any_idx: ?usize = null;
            var best_any_d2: f64 = -1.0;
            for (self.firewoods.items, 0..) |w, idx| {
                if (!w.dormant or self.isWoodTooHotToPickup(w.wood_id)) {
                    continue;
                }
                const d2: f64 = distSqF64(w.world_pos, player_pos);
                if (w.scatter_bit < 64) {
                    if (d2 > best_scatter_d2) {
                        best_scatter_d2 = d2;
                        best_scatter_idx = idx;
                    }
                } else if (d2 > best_any_d2) {
                    best_any_d2 = d2;
                    best_any_idx = idx;
                }
            }
            if (best_scatter_idx orelse best_any_idx) |idx| {
                _ = self.firewoods.swapRemove(idx);
            } else {
                return false;
            }
        }

        const is_player_dropped: bool = scatter_bit >= 64;
        const new_d2: f64 = distSqF64(world_pos, player_pos);
        var can_spawn_live: bool = self.liveFirewoodCount() < max_live_firewood;
        if (!can_spawn_live) {
            // Player-dropped branches right in front of the hiker always displace distant forest
            // deadfall instead of spawning invisible/dormant; new scatter only displaces farther wood.
            const min_d2: ?f64 = if (is_player_dropped and new_d2 < 32.0 * 32.0) null else new_d2;
            if (self.dehydrateFarthestLiveWood(phys_world, player_pos, is_player_dropped, min_d2)) {
                can_spawn_live = true;
            }
        }
        var phys_entity_id: u32 = 0;
        var dormant: bool = true;
        if (can_spawn_live) {
            phys_entity_id = try phys_world.spawnFirewoodBody(
                world_pos,
                rot,
                lin_vel,
                size.physKind(),
                size.itemId(item_registry.built_ins),
            );
            dormant = false;
        }

        const max_fuel: f32 = size.maxFuelSec();
        try self.firewoods.append(self.allocator, .{
            .wood_id = wood_id,
            .phys_entity_id = phys_entity_id,
            .size = size,
            .world_pos = world_pos,
            .rot = rot,
            .fuel_sec = max_fuel,
            .max_fuel_sec = max_fuel,
            .moisture = clamp01(initial_moisture),
            .surface_heat = 0.0,
            .char_ratio = 0.0,
            .dormant = dormant,
            .scatter_chunk = scatter_chunk,
            .scatter_bit = scatter_bit,
        });
        return true;
    }

    /// Spawn a physical piece of raw meat or brook trout into `zimrphysics` for radiant cooking.
    pub fn spawnCookingFood(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        kind: CookingFoodKind,
        world_pos: [3]f64,
        rot: Quat,
        lin_vel: [3]f32,
        initial_progress: f32,
    ) !u32 {
        const cook_id: u32 = self.next_cook_id;
        try self.spawnCookingFoodAs(
            cook_id,
            phys_world,
            item_registry,
            kind,
            world_pos,
            rot,
            lin_vel,
            initial_progress,
        );
        self.next_cook_id += 1;
        return cook_id;
    }

    /// The same for food that has its number already, from another player's game.
    pub fn spawnCookingFoodAs(
        self: *BackcountryState,
        cook_id: u32,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        kind: CookingFoodKind,
        world_pos: [3]f64,
        rot: Quat,
        lin_vel: [3]f32,
        initial_progress: f32,
    ) !void {
        if (self.findFoodIndexById(cook_id) != null) {
            return;
        }
        if (self.cooking_bodies.items.len >= max_cooking_bodies) {
            const oldest: CookingRecord = self.cooking_bodies.orderedRemove(0);
            _ = phys_world.removeDynamicBodyById(oldest.phys_entity_id);
        }
        const bi: items.BuiltInItems = item_registry.built_ins;
        const item_id: items.ItemId = if (kind == .rabbit) bi.raw_rabbit else bi.raw_trout;
        const phys_id: u32 = try phys_world.spawnCookingFoodBody(world_pos, rot, lin_vel, item_id);
        try self.cooking_bodies.append(self.allocator, .{
            .cook_id = cook_id,
            .phys_entity_id = phys_id,
            .kind = kind,
            .world_pos = world_pos,
            .rot = rot,
            .cook_progress = clamp(initial_progress, 0.0, 2.0),
        });
    }

    /// Compute a safe freeform drop spawn point `1.15 m` ahead of the player eye, clamped `0.15 m`
    /// short of any targeted block or dynamic body so dropped wood never spawns embedded in stone.
    pub fn computeFreeformDropPose(
        self: *BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        target_block: ?physics.BlockRayTarget,
        target_entity: ?physics.EntityRayHit,
    ) FreeformDropPose {
        const eye_world: [3]f64 = phys_world.eyePositionWorldF64();
        const look: Vec3 = phys_world.lookForward();
        var dist: f32 = 1.15;
        if (target_block) |tb| {
            const clamped_tb: f32 = @max(0.45, tb.distance - 0.18);
            dist = @min(dist, clamped_tb);
        }
        if (target_entity) |te| {
            const clamped_te: f32 = @max(0.45, te.distance - 0.14);
            dist = @min(dist, clamped_te);
        }
        const world_pos: [3]f64 = .{
            eye_world[0] + _f64(look[0] * dist),
            eye_world[1] + _f64(look[1] * dist),
            eye_world[2] + _f64(look[2] * dist),
        };
        // Default crosswise to look direction so laying logs criss-cross onto a pile is effortless;
        // tapping `R` toggles lengthwise alignment. Small +/-10 deg organic variation feels natural.
        const jitter: f32 = (self.nextRand01() - 0.5) * 0.34;
        const align_yaw: f32 = if (self.drop_lengthwise)
            -phys_world.yaw_rad + pi * 0.5 + jitter
        else
            -phys_world.yaw_rad + jitter;
        const rot: Quat = quatFromAxisAngle(vec(0.0, 0.0, 1.0), align_yaw);
        const vel: [3]f32 = .{ look[0] * 0.35, look[1] * 0.35, look[2] * 0.25 - 0.15 };
        return .{ .world_pos = world_pos, .rot = rot, .vel = vel };
    }

    /// Allocate or recycle one `FireElement` slot, refusing if a sibling already sits within
    /// `min_spacing_m` on the same branch so flames spread cleanly without clumping.
    pub fn trySeedFireElement(
        self: *BackcountryState,
        wood_id: u32,
        local_pos: [3]f32,
        initial_intensity: f32,
        min_spacing_m: f32,
    ) bool {
        const min_sq: f32 = min_spacing_m * min_spacing_m;
        var free_slot: ?usize = null;
        var weakest_slot: ?usize = null;
        var weakest_intensity: f32 = 0.12;

        for (self.fire_elements, 0..) |elem, idx| {
            if (!elem.active) {
                if (free_slot == null) {
                    free_slot = idx;
                }
                continue;
            }
            if (elem.wood_id == wood_id) {
                const dx: f32 = elem.local_pos[0] - local_pos[0];
                const dy: f32 = elem.local_pos[1] - local_pos[1];
                const dz: f32 = elem.local_pos[2] - local_pos[2];
                if (dx * dx + dy * dy + dz * dz < min_sq) {
                    return false;
                }
            }
            if (elem.intensity < weakest_intensity) {
                weakest_intensity = elem.intensity;
                weakest_slot = idx;
            }
        }

        const dst_idx: usize = free_slot orelse (weakest_slot orelse return false);
        self.fire_elements[dst_idx] = .{
            .active = true,
            .wood_id = wood_id,
            .local_pos = local_pos,
            .intensity = clamp(initial_intensity, 0.08, 1.0),
            .spread_timer = 2.8 + self.nextRand01() * 1.8,
            .age_sec = 0.0,
            .phase = self.nextRand01() * 2.0 * pi,
        };
        return true;
    }

    /// Which piece of wood `hit` is on, and where on it, in the wood's own frame: just inside its bark.
    pub fn pointOnWood(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        hit: physics.EntityRayHit,
    ) ?WoodPoint {
        const index: usize = self.findWoodIndexByPhysId(hit.entity_id) orelse return null;
        const pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(hit.entity_id) orelse return null;
        const local: Vec = rotate(qconj(pose.rot), hit.point_local - pose.local_pos);
        const half: [3]f32 = self.firewoods.items[index].size.visualHalfExtents();
        return .{
            .index = index,
            .local = .{
                clamp(local[0], -(half[0] - 0.03), half[0] - 0.03),
                clamp(local[1], -half[1], half[1]),
                clamp(local[2], -half[2], half[2]),
            },
        };
    }

    /// True when fires are burning or food is actively cooking, requiring 2 Hz camp snapshots.
    pub fn hasActiveCampWork(self: *const BackcountryState) bool {
        return self.activeFireElementCount() > 0 or self.cooking_bodies.items.len > 0;
    }

    /// Apply a settled resting pose (and optional guest-observed overhead shelter) reported by the
    /// peer that dropped or pushed firewood `wood_id`, keeping remote campfires grounded on Host.
    pub fn applySettledWood(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        wood_id: u32,
        place: [3]f64,
        rot: Quat,
        shelter_opt: ?f32,
    ) bool {
        const wood: *FirewoodRecord = self.findWoodById(wood_id) orelse return false;
        wood.world_pos = place;
        wood.rot = rot;
        wood.needs_settle_report = false;
        if (shelter_opt) |s| {
            wood.shelter_factor = clamp01(s);
            wood.shelter_timer = 1.0;
        }
        if (!wood.dormant and wood.phys_entity_id != 0) {
            phys_world.putBodyAt(wood.phys_entity_id, place, rot, 0.05);
        }
        return true;
    }

    /// Apply a settled resting pose reported by the peer that dropped cooking food `cook_id`.
    pub fn applySettledFood(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        cook_id: u32,
        place: [3]f64,
        rot: Quat,
    ) bool {
        const idx: usize = self.findFoodIndexById(cook_id) orelse return false;
        const food: *CookingRecord = &self.cooking_bodies.items[idx];
        food.world_pos = place;
        food.rot = rot;
        food.needs_settle_report = false;
        if (food.phys_entity_id != 0) {
            phys_world.putBodyAt(food.phys_entity_id, place, rot, 0.05);
        }
        return true;
    }

    /// Does here what a player did in another game: they held fire to the wood `named`, at `local`, and `has_caught`
    /// says whether it burns there. Strewn wood where this game has not been yet comes into it that way.
    pub fn holdFireTo(
        self: *BackcountryState,
        named: FirewoodRecord,
        local: [3]f32,
        has_caught: bool,
    ) !void {
        return self.holdFireToWithShelter(named, local, has_caught, null);
    }

    /// Same as `holdFireTo`, additionally accepting the igniting peer's observed overhead shelter
    /// factor so rain does not extinguish a guest's sheltered campfire in chunks unloaded on host.
    pub fn holdFireToWithShelter(
        self: *BackcountryState,
        named: FirewoodRecord,
        local: [3]f32,
        has_caught: bool,
        shelter_opt: ?f32,
    ) !void {
        const index: usize = self.findSameWood(named) orelse unknown: {
            const is_strewn: bool = named.scatter_bit < 64 and !self.isGathered(named);
            if (!is_strewn or self.firewoods.items.len >= max_dormant_firewood) {
                return;
            }
            var strewn: FirewoodRecord = named;
            strewn.phys_entity_id = 0;
            strewn.dormant = true;
            try self.firewoods.append(self.allocator, strewn);
            break :unknown self.firewoods.items.len - 1;
        };
        const wood: *FirewoodRecord = &self.firewoods.items[index];
        if (wood.dormant) {
            wood.world_pos = named.world_pos;
            wood.rot = named.rot;
        }
        if (shelter_opt) |s| {
            wood.shelter_factor = clamp01(s);
            wood.shelter_timer = 1.0;
        }
        wood.surface_heat = @min(2.4, wood.surface_heat + match_heat);
        // Where it has not caught it glows for a moment, as in that player's own game (`igniteWoodAtWorldHit`).
        const intensity: f32 = if (has_caught) 0.42 else 0.14;
        _ = self.trySeedFireElement(wood.wood_id, local, intensity, 0.08);
    }

    /// Ignite a targeted firewood rigid body at the **exact raycast hit point** in its body-local
    /// frame (`local_hit = rotate(qconj(body.rot), hit.point_local - body.com_pos)`).
    /// Dry twigs ignite immediately on 1 match; damp or thick logs sizzle with steam and die out.
    pub fn igniteWoodAtWorldHit(
        self: *BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        hit: physics.EntityRayHit,
        initial_intensity: f32,
        heat_injection: f32,
    ) MatchIgniteResult {
        if (!hit.kind.isFirewood()) {
            return .missed;
        }
        const point: WoodPoint = self.pointOnWood(phys_world, hit) orelse return .no_wood_record;
        const wood: *FirewoodRecord = &self.firewoods.items[point.index];

        const hit_world: [3]f64 = .{
            _f64(phys_world.floating_origin[0]) + _f64(hit.point_local[0]),
            _f64(phys_world.floating_origin[1]) + _f64(hit.point_local[1]),
            _f64(phys_world.floating_origin[2]) + _f64(hit.point_local[2]),
        };
        self.emitSparkBurst(hit_world, 8, 1.0);
        self.match_flare_timer = 0.55;

        wood.surface_heat = @min(2.4, wood.surface_heat + heat_injection);
        const effective_threshold: f32 = wood.size.ignitionThreshold() * (1.0 + 2.0 * wood.moisture);
        if (wood.surface_heat >= effective_threshold) {
            _ = self.trySeedFireElement(wood.wood_id, point.local, initial_intensity, 0.08);
            // The last fire the hiker lit is their camp.
            self.vitals.last_camp_pos = .{ hit_world[0], hit_world[1], hit_world[2] + 1.5 };
            return .ignited;
        }

        // Not enough heat yet (too thick or rain-soaked): emit brief sizzle steam & dying ember.
        _ = self.trySeedFireElement(wood.wood_id, point.local, 0.14, 0.08);
        var s: usize = 0;
        while (s < 4) : (s += 1) {
            self.emitParticle(.{
                .kind = .steam,
                .world_pos = hit_world,
                .vel = .{ (self.nextRand01() - 0.5) * 0.25, (self.nextRand01() - 0.5) * 0.25, 0.55 },
                .max_age = 0.9,
                .size = 0.055,
            });
        }
        return .fizzled_wet_or_thick;
    }

    /// Advance the emergency craftable Bow Drill while holding LMB on a dry twig (`3.0 s` friction).
    pub fn stepBowDrill(
        self: *BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        target_entity: ?physics.EntityRayHit,
        holding_lmb: bool,
        dt: f32,
    ) bool {
        if (!holding_lmb) {
            self.bow_drill_progress = @max(0.0, self.bow_drill_progress - dt * 1.5);
            return false;
        }
        const hit: physics.EntityRayHit = target_entity orelse {
            self.bow_drill_progress = 0.0;
            return false;
        };
        if (hit.kind != .firewood_twig or hit.distance > 3.2) {
            self.bow_drill_progress = 0.0;
            return false;
        }
        const wood_idx: usize = self.findWoodIndexByPhysId(hit.entity_id) orelse return false;
        const wood: *const FirewoodRecord = &self.firewoods.items[wood_idx];
        if (wood.wood_id != self.bow_drill_target_wood_id) {
            self.bow_drill_target_wood_id = wood.wood_id;
            self.bow_drill_progress = 0.0;
        }
        if (wood.moisture > 0.45) {
            return false;
        }
        self.bow_drill_progress += dt;
        if (self.nextRand01() < dt * 8.0) {
            const hit_world: [3]f64 = .{
                _f64(phys_world.floating_origin[0]) + _f64(hit.point_local[0]),
                _f64(phys_world.floating_origin[1]) + _f64(hit.point_local[1]),
                _f64(phys_world.floating_origin[2]) + _f64(hit.point_local[2]),
            };
            self.emitParticle(.{
                .kind = .steam,
                .world_pos = hit_world,
                .vel = .{ 0.0, 0.0, 0.45 },
                .max_age = 0.7,
                .size = 0.04,
            });
        }
        if (self.bow_drill_progress >= 3.0) {
            self.bow_drill_progress = 0.0;
            const res: MatchIgniteResult = self.igniteWoodAtWorldHit(phys_world, hit, 0.24, 0.40);
            return res == .ignited;
        }
        return false;
    }

    /// Note that a strewn piece of wood is gone from its place for good, so that local kindling depletes.
    fn noteGathered(self: *BackcountryState, wood: FirewoodRecord) void {
        if (wood.scatter_bit >= 64) {
            return;
        }
        const prev_mask: u64 = self.gathered_scatter.get(wood.scatter_chunk) orelse 0;
        const next_mask: u64 = prev_mask | (@as(u64, 1) << @intCast(wood.scatter_bit));
        self.gathered_scatter.put(self.allocator, wood.scatter_chunk, next_mask) catch |err| {
            std.log.warn("cubyz backcountry scatter bit update failed: {s}", .{@errorName(err)});
        };
    }

    /// Whether a strewn piece of wood is gone from its place for good.
    fn isGathered(self: *const BackcountryState, wood: FirewoodRecord) bool {
        if (wood.scatter_bit >= 64) {
            return false;
        }
        const mask: u64 = self.gathered_scatter.get(wood.scatter_chunk) orelse 0;
        return (mask & (@as(u64, 1) << @intCast(wood.scatter_bit))) != 0;
    }

    /// Whether the piece of wood that was strewn at a cell's site is still in the world, wherever it was carried.
    fn isStrewnWoodThere(
        self: *const BackcountryState,
        cell: [2]i32,
        site_idx: usize,
    ) bool {
        for (self.firewoods.items) |wood| {
            if (wood.scatter_bit == site_idx and eql(i32, &wood.scatter_chunk, &cell)) {
                return true;
            }
        }
        return false;
    }

    /// Deterministically populate forest-floor deadfall twigs, fallen branches, thick logs, and
    /// streamside river stones for one chunk column of full detail, honoring `GatheredScatterMask`.
    /// Called each time that the column comes (`ClientApp.streamLand` in `cubyz.zig`).
    pub fn populateChunkScatter(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        column: voxel.ChunkPosition,
    ) void {
        // Wood has a record that says whether it is still there. Stones have none: they come once.
        const column_key: [2]i32 = .{ column.world_x, column.world_y };
        const comes_first_time: bool = !self.populated_scatter_chunks.contains(column_key);
        self.populated_scatter_chunks.put(self.allocator, column_key, {}) catch return;

        // A cell is several columns wide, and each column puts down what lies in it.
        const cell: [2]i32 = .{
            @divFloor(column.world_x, scatter_cell_width),
            @divFloor(column.world_y, scatter_cell_width),
        };
        const gathered_mask: u64 = self.gathered_scatter.get(cell) orelse 0;
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const cell_seed: u64 = hashU64(
            self.world_seed ^
                (@as(u64, @bitCast(@as(i64, cell[0]))) *% 0x9E37_79B1) ^
                (@as(u64, @bitCast(@as(i64, cell[1]))) *% 0x85EB_CA77),
        );

        // Candidate natural forest-floor sites (twigs, branches, rare thick logs).
        for (0..scatter_sites_per_cell) |site_idx| {
            const h0: u64 = hashU64(cell_seed +% @as(u64, site_idx) *% 0x4CF5_AD43);
            // The block in the middle of one of the cell's square meters.
            const x_m: i32 = @intCast(h0 & 31);
            const y_m: i32 = @intCast((h0 >> 8) & 31);
            const wx: i32 = cell[0] * scatter_cell_width + x_m * voxel.blocks_per_m + @divFloor(voxel.blocks_per_m, 2);
            const wy: i32 = cell[1] * scatter_cell_width + y_m * voxel.blocks_per_m + @divFloor(voxel.blocks_per_m, 2);
            const home: voxel.ChunkPosition = .fromWorldPos(.{ wx, wy, column.world_z }, .lod_1);
            if (home.world_x != column.world_x or home.world_y != column.world_y) {
                continue;
            }
            const bit_mask: u64 = @as(u64, 1) << @intCast(site_idx);
            if ((gathered_mask & bit_mask) != 0 or self.isStrewnWoodThere(cell, site_idx)) {
                continue;
            }
            const col: terrain.ColumnSample = world.terrain_generator.sampleColumn(wx, wy);
            if (col.isWet()) {
                continue;
            }
            // Only scatter in loaded LOD-0 terrain where surface block is dry ground.
            const surface_blk: voxel.Block = world.getLoadedBlock(wx, wy, col.surface_height) orelse continue;
            const above_blk: voxel.Block = world.getLoadedBlock(wx, wy, col.surface_height + 1) orelse .air;
            if (!above_blk.isAir()) {
                continue;
            }
            const is_forest_floor: bool = surface_blk.typ == bb.grass or
                surface_blk.typ == bb.flower_meadow or
                surface_blk.typ == bb.dirt or
                surface_blk.typ == bb.snow;
            const is_creek_edge: bool = surface_blk.typ == bb.river_pebbles or surface_blk.typ == bb.sand;

            const yaw: f32 = hashUnitF32(h0 ^ 0xA1B2) * 2.0 * pi;
            const rot: Quat = quatFromAxisAngle(vec(0.0, 0.0, 1.0), yaw);
            const floor_m: [3]f64 = voxel.floorOf(.{ wx, wy, col.surface_height + 1 });

            if (is_forest_floor) {
                const roll: u32 = @truncate((h0 >> 16) % 100);
                // Under trees lie twigs, branches and some thick logs. Few twigs lie out in the open.
                const woods: f32 = world.terrain_generator.woodsAt(
                    &col,
                    @floatCast(floor_m[0]),
                    @floatCast(floor_m[1]),
                );
                const is_under_trees: bool = hashUnitF32(h0 ^ 0x7E4E) < 1.6 * woods;
                if (!is_under_trees and roll >= 25) {
                    continue;
                }
                const size: FirewoodSize = if (roll < 56)
                    .twig
                else if (roll < 86)
                    .branch
                else
                    .log;
                // It lies over the highest ground below it, or it would start inside a step.
                const half_length_m: f64 = size.visualHalfExtents()[0];
                var highest: i32 = col.surface_height;
                for ([_]f64{ -half_length_m, half_length_m }) |along_m| {
                    const end: [3]i32 = voxel.blockAt(.{
                        floor_m[0] + along_m * _f64(cosRad(yaw)),
                        floor_m[1] + along_m * _f64(sinRad(yaw)),
                        floor_m[2],
                    });
                    highest = @max(highest, world.terrain_generator.sampleColumn(end[0], end[1]).surface_height);
                }
                // Nothing stays lying across the foot of a cliff.
                if (highest > col.surface_height + voxel.blocks_per_m) {
                    continue;
                }
                _ = self.spawnFirewood(
                    phys_world,
                    item_registry,
                    size,
                    .{ floor_m[0], floor_m[1], voxel.heightOf(highest + 1) + 0.12 },
                    rot,
                    .{ 0.0, 0.0, 0.0 },
                    0.06,
                    cell,
                    @intCast(site_idx),
                ) catch break;
            } else if (is_creek_edge and site_idx < 3 and comes_first_time) {
                // Scatter smooth river stones right along mountain streams for hearth rings & cairns.
                _ = phys_world.spawnHearthStoneBody(
                    .{ floor_m[0], floor_m[1], floor_m[2] + 0.12 },
                    rot,
                    .{ 0.0, 0.0, 0.0 },
                    item_registry.built_ins.river_stone,
                ) catch break;
            }
        }
    }

    /// 5 Hz emergent fire simulation (`dt = 0.20 s`):
    ///   - Cooperative cluster heat (`0.48 m`)
    ///   - Overhead shelter up to 10 m & rain damping
    ///   - Moisture drying + white steam wisps
    ///   - Fuel consumption & `char_ratio`
    ///   - Axial creep along the same branch (`+/- 0.18 m`)
    ///   - Upward-biased convective jump (`2.2x` upward boost within `0.58 m`)
    ///   - Burnout spark shower + **mandatory wake-before-`removeBody`** physical pile collapse!
    pub fn stepFireElements(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *physics.VoxelPhysicsWorld,
        dt: f32,
    ) void {
        // 1. Pre-resolve live world positions of all active fire elements once per 5 Hz tick.
        var elem_world_pos: [max_fire_elements][3]f64 = @splat(.{ 0.0, 0.0, 0.0 });
        var elem_valid: [max_fire_elements]bool = @splat(false);
        for (self.fire_elements, 0..) |elem, idx| {
            if (!elem.active) {
                continue;
            }
            if (self.fireElementWorldPos(phys_world, elem)) |wp| {
                elem_world_pos[idx] = wp;
                elem_valid[idx] = true;
            } else {
                self.fire_elements[idx].active = false;
            }
        }

        // 2. Refresh wood surface-heat decay, moisture exposure, and cached overhead shelter check.
        for (self.firewoods.items) |*wood| {
            wood.surface_heat = @max(0.0, wood.surface_heat - 0.045 * dt);
            wood.shelter_timer -= dt;
            if (wood.shelter_timer <= 0.0) {
                wood.shelter_timer = 1.0;
                if (world.isKnown(voxel.blockAt(wood.world_pos))) {
                    wood.shelter_factor = computeOverheadShelter(world, wood.world_pos);
                }
            }
            const exposed_rain: f32 = self.rain_intensity * (1.0 - wood.shelter_factor);
            if (exposed_rain > 0.01) {
                wood.moisture = clamp01(wood.moisture + exposed_rain * 0.06 * dt);
            } else {
                wood.moisture = @max(0.0, wood.moisture - 0.004 * dt);
            }
        }

        // 3. Step every active cellular FireElement (intensity, drying, fuel burn, axial creep, convection).
        const player_m: [3]f64 = phys_world.worldPositionF64();
        var new_seeds: [16]PendingFireSeed = undefined;
        var new_seed_count: usize = 0;

        for (&self.fire_elements, 0..) |*elem, idx| {
            if (!elem.active or !elem_valid[idx]) {
                continue;
            }
            const wood: *FirewoodRecord = self.findWoodById(elem.wood_id) orelse {
                elem.active = false;
                continue;
            };
            elem.age_sec += dt;
            elem.spread_timer -= dt;
            const wp: [3]f64 = elem_world_pos[idx];

            // Cooperative cluster heat from neighboring active FireElements within 0.48 m.
            var cluster_heat: f32 = 0.0;
            for (self.fire_elements, 0..) |other, o_idx| {
                if (!other.active or !elem_valid[o_idx] or o_idx == idx) {
                    continue;
                }
                const dx: f32 = @floatCast(elem_world_pos[o_idx][0] - wp[0]);
                const dy: f32 = @floatCast(elem_world_pos[o_idx][1] - wp[1]);
                const dz: f32 = @floatCast(elem_world_pos[o_idx][2] - wp[2]);
                const dist_sq: f32 = dx * dx + dy * dy + dz * dz;
                if (dist_sq < 0.48 * 0.48) {
                    const dist: f32 = sqrt(dist_sq);
                    cluster_heat += other.intensity * clamp01(1.0 - dist / 0.48);
                }
            }

            // Distant fires decay slowly so abandoned camps eventually burn down to coals.
            var is_left_behind: bool = isLeftBehind(wp, player_m);
            for (self.others_m[0..self.other_count]) |other_m| {
                is_left_behind = is_left_behind and isLeftBehind(wp, other_m);
            }
            const exposed_rain: f32 = self.rain_intensity * (1.0 - wood.shelter_factor);
            const effective_threshold: f32 = wood.size.ignitionThreshold() * (1.0 + 2.0 * wood.moisture);
            const sustained: bool = wood.surface_heat >= effective_threshold * 0.72 or
                elem.intensity > 0.25 or
                cluster_heat > 0.35;

            if (is_left_behind) {
                elem.intensity -= 0.025 * dt;
            } else if (!sustained or exposed_rain > 0.55) {
                const rain_damp: f32 = 0.09 + 0.18 * exposed_rain;
                elem.intensity -= rain_damp * dt;
            } else {
                const target_intensity: f32 = clamp(
                    0.44 + cluster_heat * 0.28 - wood.moisture * 0.35 - exposed_rain * 0.45,
                    0.16,
                    1.0,
                );
                elem.intensity += (target_intensity - elem.intensity) * clamp01(dt * 0.55);
                wood.surface_heat = @max(wood.surface_heat, effective_threshold * 0.90);
            }

            if (elem.intensity < 0.06) {
                elem.active = false;
                continue;
            }

            // Active flame dries host moisture (releasing white steam while damp) and burns fuel.
            if (wood.moisture > 0.20 and self.nextRand01() < 0.35) {
                self.emitParticle(.{
                    .kind = .steam,
                    .world_pos = .{ wp[0], wp[1], wp[2] + 0.08 },
                    .vel = .{ (self.nextRand01() - 0.5) * 0.20, (self.nextRand01() - 0.5) * 0.20, 0.55 },
                    .max_age = 1.0,
                    .size = 0.055,
                });
            }
            wood.moisture = @max(0.0, wood.moisture - (0.08 + 0.14 * elem.intensity) * dt);
            const burn_rate: f32 = (0.45 + 0.75 * elem.intensity) * (1.0 - 0.35 * wood.moisture);
            wood.fuel_sec = @max(0.0, wood.fuel_sec - burn_rate * dt);
            wood.char_ratio = clamp01(1.0 - wood.fuel_sec / @max(wood.max_fuel_sec, 1.0));

            // Slow axial creep along the same branch (+/- 0.18 m along local X).
            if (!is_left_behind and elem.intensity > 0.42 and elem.spread_timer <= 0.0) {
                elem.spread_timer = 2.8 + self.nextRand01() * 1.8;
                const vis_half: [3]f32 = wood.size.visualHalfExtents();
                const step_sign: f32 = if (self.nextRand01() < 0.5) -1.0 else 1.0;
                const creep_x: f32 = clamp(
                    elem.local_pos[0] + step_sign * 0.18,
                    -(vis_half[0] - 0.04),
                    vis_half[0] - 0.04,
                );
                if (new_seed_count < new_seeds.len) {
                    new_seeds[new_seed_count] = .{
                        .wood_id = wood.wood_id,
                        .local_pos = .{ creep_x, elem.local_pos[1], elem.local_pos[2] },
                        .intensity = 0.28,
                    };
                    new_seed_count += 1;
                }
            }

            // Upward-biased convective heat transfer onto neighboring branches within 0.58 m!
            if (!is_left_behind) {
                const elem_local_v: Vec = phys_world.worldToLocal(wp);
                for (self.firewoods.items) |*neighbor| {
                    if (neighbor.wood_id == wood.wood_id) {
                        continue;
                    }
                    const n_dx: f64 = neighbor.world_pos[0] - wp[0];
                    const n_dy: f64 = neighbor.world_pos[1] - wp[1];
                    const n_dz: f64 = neighbor.world_pos[2] - wp[2];
                    if (n_dx * n_dx + n_dy * n_dy + n_dz * n_dz > 1.60 * 1.60) {
                        continue;
                    }
                    const n_center: Vec = phys_world.worldToLocal(neighbor.world_pos);
                    const n_half: [3]f32 = neighbor.size.visualHalfExtents();
                    const n_axis: Vec = rotate(neighbor.rot, vec(n_half[0], 0.0, 0.0));
                    const closest: Vec = closestPointOnSegment(n_center - n_axis, n_center + n_axis, elem_local_v);
                    const diff: Vec = closest - elem_local_v;
                    const dist: f32 = length3(diff);
                    if (dist >= 0.58) {
                        continue;
                    }
                    const dz_f: f32 = diff[2];
                    const convection_bias: f32 = if (dz_f > 0.0)
                        1.0 + 1.2 * clamp01(dz_f / 0.45)
                    else
                        0.75;
                    const falloff: f32 = 1.0 - dist / 0.58;
                    const heat_transfer: f32 = elem.intensity * convection_bias * falloff * falloff * 0.65 * dt;
                    neighbor.moisture = @max(0.0, neighbor.moisture - heat_transfer * 0.45);
                    neighbor.surface_heat = @min(2.6, neighbor.surface_heat + heat_transfer);

                    const n_thresh: f32 = neighbor.size.ignitionThreshold() * (1.0 + 2.0 * neighbor.moisture);
                    if (neighbor.surface_heat >= n_thresh and new_seed_count < new_seeds.len) {
                        const local_hit: Vec = rotate(qconj(neighbor.rot), closest - n_center);
                        const clamped_hit: [3]f32 = .{
                            clamp(local_hit[0], -(n_half[0] - 0.04), n_half[0] - 0.04),
                            clamp(local_hit[1], -n_half[1], n_half[1]),
                            clamp(local_hit[2], -n_half[2], n_half[2]),
                        };
                        new_seeds[new_seed_count] = .{
                            .wood_id = neighbor.wood_id,
                            .local_pos = clamped_hit,
                            .intensity = 0.30,
                        };
                        new_seed_count += 1;
                    }
                }
            }
        }

        // Apply queued axial creep / convective ignition seeds cleanly after iteration.
        var seed_i: usize = 0;
        while (seed_i < new_seed_count) : (seed_i += 1) {
            const s: PendingFireSeed = new_seeds[seed_i];
            _ = self.trySeedFireElement(s.wood_id, s.local_pos, s.intensity, 0.12);
        }

        // 4. Burnout & physical pile collapse! A guest's wood goes when the host says that it is gone.
        if (self.is_guest) {
            return;
        }
        var wood_idx: usize = 0;
        while (wood_idx < self.firewoods.items.len) {
            const wood: FirewoodRecord = self.firewoods.items[wood_idx];
            if (wood.fuel_sec > 0.0) {
                wood_idx += 1;
                continue;
            }
            // Emit rising HDR ember sparks along the collapsing branch.
            self.emitSparkBurst(wood.world_pos, 18, 1.35);

            // Detach all FireElements hosted by this burned-out wood and share residual heat burst.
            for (&self.fire_elements) |*elem| {
                if (elem.active and elem.wood_id == wood.wood_id) {
                    elem.active = false;
                }
            }
            for (self.firewoods.items) |*other| {
                if (other.wood_id == wood.wood_id) {
                    continue;
                }
                const dx: f64 = other.world_pos[0] - wood.world_pos[0];
                const dy: f64 = other.world_pos[1] - wood.world_pos[1];
                const dz: f64 = other.world_pos[2] - wood.world_pos[2];
                if (dx * dx + dy * dy + dz * dz < 1.1 * 1.1) {
                    other.surface_heat = @min(2.6, other.surface_heat + 0.35);
                }
            }

            // Stacked logs above collapse into the hot embers.
            removeWoodBody(phys_world, wood);
            self.noteGathered(wood);
            _ = self.firewoods.swapRemove(wood_idx);
            self.burnout_events_total += 1;
        }
    }

    /// Synchronize live firewood transforms from `zimrphysics`. Where `looks_at_land`, also dehydrate
    /// sticks whose land is not there, which `VoxelPhysicsWorld` holds in their places until then, and
    /// rehydrate dormant ones whose land has come back (up to `max_live_firewood`).
    pub fn syncFirewoodStasis(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        looks_at_land: bool,
    ) void {
        var live_count: usize = 0;
        for (self.firewoods.items) |*wood| {
            if (!wood.dormant and wood.phys_entity_id != 0) {
                if (phys_world.findDynamicBodyPose(wood.phys_entity_id)) |pose| {
                    wood.world_pos = pose.world_pos;
                    wood.rot = pose.rot;
                }
                if (looks_at_land and !phys_world.isLandThere(wood.world_pos)) {
                    _ = phys_world.removeDynamicBodyById(wood.phys_entity_id);
                    wood.phys_entity_id = 0;
                    wood.dormant = true;
                } else {
                    live_count += 1;
                }
            }
        }

        // Rehydrate closest dormant branches whose land is loaded, prioritizing player-dropped camp
        // wood and swapping out distant forest scatter if nearby sticks would otherwise stay hidden.
        if (looks_at_land) {
            const player_pos: [3]f64 = phys_world.worldPositionF64();
            var attempts: usize = 0;
            while (attempts < max_live_firewood) : (attempts += 1) {
                var best_idx: ?usize = null;
                var best_score: f64 = 1.0e30;
                var best_d2: f64 = 1.0e30;
                for (self.firewoods.items, 0..) |wood, idx| {
                    if (!wood.dormant or !phys_world.isLandThere(wood.world_pos)) {
                        continue;
                    }
                    const d2: f64 = distSqF64(wood.world_pos, player_pos);
                    const score: f64 = if (wood.scatter_bit >= 64) d2 * 0.25 else d2;
                    if (score < best_score) {
                        best_score = score;
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
                const idx: usize = best_idx orelse break;
                const wood: *FirewoodRecord = &self.firewoods.items[idx];
                if (live_count >= max_live_firewood) {
                    if (best_d2 > 24.0 * 24.0) {
                        break;
                    }
                    const freed: bool = self.dehydrateFarthestLiveWood(
                        phys_world,
                        player_pos,
                        wood.scatter_bit >= 64,
                        best_d2 + 16.0,
                    );
                    if (!freed) {
                        break;
                    }
                    live_count -= 1;
                }
                if (phys_world.spawnFirewoodBody(
                    wood.world_pos,
                    wood.rot,
                    .{ 0.0, 0.0, 0.0 },
                    wood.size.physKind(),
                    wood.size.itemId(item_registry.built_ins),
                )) |new_phys_id| {
                    wood.phys_entity_id = new_phys_id;
                    wood.dormant = false;
                    live_count += 1;
                } else |_| {
                    break;
                }
            }
        }
    }

    /// Advance physical radiant cooking for both dropped `CookingRecord`s and raw food held in hand.
    fn stepCooking(
        self: *BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        player_inventory: ?*items.Inventory,
        selected_slot: usize,
        dt: f32,
    ) void {
        // 1. Dropped physical meat/trout bodies near active FireElements.
        for (self.cooking_bodies.items) |*rec| {
            if (phys_world.findDynamicBodyPose(rec.phys_entity_id)) |pose| {
                rec.world_pos = pose.world_pos;
                rec.rot = pose.rot;
            }
            var heat_sum: f32 = 0.0;
            for (self.fire_elements) |elem| {
                if (!elem.active) {
                    continue;
                }
                const fwp: [3]f64 = self.fireElementWorldPos(phys_world, elem) orelse continue;
                const dx: f32 = @floatCast(rec.world_pos[0] - fwp[0]);
                const dy: f32 = @floatCast(rec.world_pos[1] - fwp[1]);
                const dz: f32 = @floatCast(rec.world_pos[2] - fwp[2]);
                const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
                if (dist < 1.15) {
                    heat_sum += elem.intensity * clamp01(1.0 - dist / 1.15);
                }
            }
            if (heat_sum > 0.02) {
                rec.cook_progress = @min(2.0, rec.cook_progress + heat_sum * 0.045 * dt);
                rec.steam_timer -= dt;
                if (rec.cook_progress >= 0.45 and rec.steam_timer <= 0.0) {
                    rec.steam_timer = if (rec.cook_progress >= 1.60) 0.25 else 0.35;
                    self.emitParticle(.{
                        .kind = if (rec.cook_progress >= 1.60) .smoke else .steam,
                        .world_pos = .{ rec.world_pos[0], rec.world_pos[1], rec.world_pos[2] + 0.06 },
                        .vel = .{ (self.nextRand01() - 0.5) * 0.14, (self.nextRand01() - 0.5) * 0.14, 0.42 },
                        .max_age = 0.95,
                        .size = 0.048,
                    });
                }
            }
        }

        // 2. Radiant cooking of raw rabbit / brook trout held out directly beside the flames!
        const inv: *items.Inventory = player_inventory orelse {
            self.held_cook_progress = 0.0;
            return;
        };
        if (selected_slot >= inv.slots.len) {
            self.held_cook_progress = 0.0;
            return;
        }
        const slot: *items.ItemStack = &inv.slots[selected_slot];
        const bi: items.BuiltInItems = item_registry.built_ins;
        const held_item_id: items.ItemId = switch (slot.payload) {
            .base_item => |id| id,
            else => {
                self.held_cook_progress = 0.0;
                return;
            },
        };
        if (held_item_id != bi.raw_rabbit and held_item_id != bi.raw_trout) {
            self.held_cook_progress = 0.0;
            return;
        }
        if (held_item_id != self.held_cook_item_id) {
            self.held_cook_item_id = held_item_id;
            self.held_cook_progress = 0.0;
        }
        const eye_w: [3]f64 = phys_world.eyePositionWorldF64();
        const look: Vec3 = phys_world.lookForward();
        const hand_w: [3]f64 = .{
            eye_w[0] + _f64(look[0]) * 0.72,
            eye_w[1] + _f64(look[1]) * 0.72,
            eye_w[2] + _f64(look[2]) * 0.72 - 0.18,
        };
        var hand_heat: f32 = 0.0;
        for (self.fire_elements) |elem| {
            if (!elem.active) {
                continue;
            }
            const fwp: [3]f64 = self.fireElementWorldPos(phys_world, elem) orelse continue;
            const dx: f32 = @floatCast(hand_w[0] - fwp[0]);
            const dy: f32 = @floatCast(hand_w[1] - fwp[1]);
            const dz: f32 = @floatCast(hand_w[2] - fwp[2]);
            const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
            if (dist < 1.25) {
                hand_heat += elem.intensity * clamp01(1.0 - dist / 1.25);
            }
        }
        if (hand_heat > 0.08) {
            self.held_cook_progress += hand_heat * 0.050 * dt;
            if (self.held_cook_progress >= 0.45 and self.nextRand01() < dt * 3.5) {
                self.emitParticle(.{
                    .kind = .steam,
                    .world_pos = hand_w,
                    .vel = .{ 0.0, 0.0, 0.45 },
                    .max_age = 0.75,
                    .size = 0.04,
                });
            }
            if (self.held_cook_progress >= 1.0) {
                self.held_cook_progress = 0.0;
                self.held_cook_completions +|= 1;
                const cooked_id: items.ItemId = if (held_item_id == bi.raw_rabbit)
                    bi.cooked_rabbit
                else
                    bi.cooked_trout;
                if (slot.count > 1) {
                    slot.count -= 1;
                    _ = inv.insertStack(item_registry, items.ItemStack.fromBaseItem(cooked_id, 1));
                } else {
                    slot.* = items.ItemStack.fromBaseItem(cooked_id, 1);
                }
            }
        } else {
            self.held_cook_progress = @max(0.0, self.held_cook_progress - dt * 0.05);
        }
    }

    /// Measure line-of-sight radiant campfire warmth (`0.0..1.0`) at `player_chest_world`.
    pub fn computeFireWarmthAt(
        self: *const BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        player_chest_world: [3]f64,
    ) f32 {
        var warmth: f32 = 0.0;
        for (self.fire_elements) |elem| {
            if (!elem.active or elem.intensity < 0.08) {
                continue;
            }
            const fwp: [3]f64 = self.fireElementWorldPos(phys_world, elem) orelse continue;
            const dx: f32 = @floatCast(player_chest_world[0] - fwp[0]);
            const dy: f32 = @floatCast(player_chest_world[1] - fwp[1]);
            const dz: f32 = @floatCast(player_chest_world[2] - fwp[2]);
            const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
            if (dist >= 4.8) {
                continue;
            }
            // The warmth comes from the flame, which stands above the low steps of the ground around it.
            const flame_m: [3]f64 = .{ fwp[0], fwp[1], fwp[2] + 0.3 };
            if (!hasFireLineOfSight(world, flame_m, player_chest_world)) {
                continue;
            }
            const lin: f32 = clamp01(1.0 - dist / 4.8);
            warmth += elem.intensity * pow(lin, 1.6);
        }
        return clamp01(warmth);
    }

    /// Goes through `dt` seconds of the hiker's day: how far they have come, how warm the fires close by are, what they
    /// need, and their breath in cold air.
    pub fn stepVitals(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        clock: BackcountryClock,
        player_world_pos: [3]f64,
        creative_mode: bool,
        dt: f32,
    ) void {
        self.vitals.days_survived = clock.day_number;
        if (self.vitals.has_prev_pos) {
            const dx: f64 = player_world_pos[0] - self.vitals.last_player_pos[0];
            const dy: f64 = player_world_pos[1] - self.vitals.last_player_pos[1];
            const step_d: f64 = @sqrt(dx * dx + dy * dy);
            if (step_d < 20.0) {
                self.vitals.distance_hiked_m += step_d;
            }
        }
        self.vitals.last_player_pos = player_world_pos;
        self.vitals.has_prev_pos = true;

        // Four times a second is enough to look for a fire, a roof and snow.
        self.vitals.since_look_s += dt;
        if (self.vitals.since_look_s >= 0.25) {
            const chest_pos: [3]f64 = .{ player_world_pos[0], player_world_pos[1], player_world_pos[2] + 0.45 };
            self.vitals.raw_fire_warmth = self.computeFireWarmthAt(world, phys_world, chest_pos);
            // Leaves are no roof: in the woods they hang over seven tenths of the ground, and nobody would be cold. But
            // they keep off the snow that falls: `stepWeather` draws no flake under them.
            const shelter: f32 = computeOverheadShelter(world, chest_pos);
            const is_snowed_on: bool = self.weather.snow_intensity > 0.15 and shelter < 0.45;
            const place: needs.Place = if (self.vitals.raw_fire_warmth > 0.15 or shelter > 0.8)
                .warm
            else if (clock.is_night or is_snowed_on or isOnSnow(world, player_world_pos))
                .cold
            else
                .mild;
            if (!creative_mode) {
                self.vitals.needs.step(place, self.vitals.since_look_s);
            }
            self.vitals.since_look_s = 0.0;
        }
        const smooth_alpha: f32 = clamp01(dt * 4.5);
        self.vitals.fire_warmth += (self.vitals.raw_fire_warmth - self.vitals.fire_warmth) * smooth_alpha;

        // In creative mode a fire glows as in any other, but nobody needs anything.
        if (creative_mode) {
            self.vitals.needs.hush();
            return;
        }

        // Breath shows white in cold air, at night and high up, every 2.4 s. It comes from the air: it says nothing
        // of how cold the hiker is.
        if (clock.is_night or player_world_pos[2] > 85.0) {
            self.vitals.breath_timer -= dt;
            if (self.vitals.breath_timer <= 0.0) {
                self.vitals.breath_timer = 2.4;
                const eye_w: [3]f64 = phys_world.eyePositionWorldF64();
                const look: Vec3 = phys_world.lookForward();
                self.emitParticle(.{
                    .kind = .breath,
                    .world_pos = .{
                        eye_w[0] + _f64(look[0]) * 0.42,
                        eye_w[1] + _f64(look[1]) * 0.42,
                        eye_w[2] + _f64(look[2]) * 0.42 - 0.10,
                    },
                    .vel = .{ look[0] * 0.35, look[1] * 0.35, 0.22 },
                    .max_age = 1.1,
                    .size = 0.042,
                });
            }
        }
    }

    /// Main per-frame update called from `ClientApp.stepPlayerAndWorldInteractions`.
    pub fn step(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        player_inventory: ?*items.Inventory,
        selected_slot: usize,
        creative_mode: bool,
        dt: f32,
    ) void {
        const clamped_dt: f32 = clamp(dt, 0.0, 0.10);
        self.sim_time_sec += clamped_dt;
        self.match_flare_timer = @max(0.0, self.match_flare_timer - clamped_dt);

        // 1. Magnetic compass needle spring tracks world North (+Y).
        self.compass.step(phys_world.yaw_rad, clamped_dt);

        // 2. Sync live firewood poses every frame; look at 1 Hz which of it has its land.
        const player_world_pos: [3]f64 = phys_world.worldPositionF64();
        self.stasis_accum += clamped_dt;
        const looks_at_land: bool = self.stasis_accum >= 1.0;
        if (looks_at_land) {
            self.stasis_accum = 0.0;
        }
        self.syncFirewoodStasis(phys_world, item_registry, looks_at_land);

        // 3. 5 Hz emergent fire simulation.
        self.fire_step_accum += clamped_dt;
        while (self.fire_step_accum >= 0.20) {
            self.fire_step_accum -= 0.20;
            self.stepFireElements(world, phys_world, 0.20);
        }

        // 4. Radiant physical cooking (dropped & held).
        self.stepCooking(phys_world, item_registry, player_inventory, selected_slot, clamped_dt);

        // 5. Towering campfire smoke plumes & occasional rising sparks (wayfinding beacon!).
        self.smoke_accum += clamped_dt;
        if (self.smoke_accum >= 0.12) {
            self.smoke_accum = 0.0;
            var lights: [max_clustered_fire_lights]ClusteredFireLight = @splat(.{});
            const light_count: usize = self.clusterFireLights(phys_world, phys_world.eyePositionLocal(), &lights);
            var li: usize = 0;
            while (li < light_count) : (li += 1) {
                const fl: ClusteredFireLight = lights[li];
                if (fl.intensity < 0.25) {
                    continue;
                }
                const wp: [3]f64 = .{
                    _f64(phys_world.floating_origin[0]) + _f64(fl.local_pos[0]),
                    _f64(phys_world.floating_origin[1]) + _f64(fl.local_pos[1]),
                    _f64(phys_world.floating_origin[2]) + _f64(fl.local_pos[2]) + 0.35,
                };
                const aside_m: f32 = 0.24;
                self.emitParticle(.{
                    .kind = .smoke,
                    .world_pos = .{
                        wp[0] + _f64((self.nextRand01() - 0.5) * aside_m),
                        wp[1] + _f64((self.nextRand01() - 0.5) * aside_m),
                        wp[2],
                    },
                    .vel = .{
                        self.wind_dir_xy[0] * self.wind_speed * 0.9,
                        self.wind_dir_xy[1] * self.wind_speed * 0.9,
                        1.45 + @min(fl.intensity, 2.0) * 0.45,
                    },
                    .max_age = 9.5,
                    .size = 0.07 + self.nextRand01() * 0.05 + @min(fl.intensity, 2.0) * 0.015,
                });
                if (self.nextRand01() < 0.30) {
                    self.emitSparkBurst(wp, 1, 0.85);
                }
            }
        }

        // 6. Advance spark, steam, towering smoke, and cold breath particles.
        var p_idx: usize = 0;
        while (p_idx < self.particles.items.len) {
            var p: *BackcountryParticle = &self.particles.items[p_idx];
            p.age += clamped_dt;
            if (p.age >= p.max_age) {
                _ = self.particles.swapRemove(p_idx);
                continue;
            }
            if (p.kind == .spark) {
                p.vel[2] -= 1.4 * clamped_dt;
                p.vel[0] += self.wind_dir_xy[0] * self.wind_speed * 0.5 * clamped_dt;
                p.vel[1] += self.wind_dir_xy[1] * self.wind_speed * 0.5 * clamped_dt;
            } else if (p.kind == .smoke) {
                p.vel[0] += (self.wind_dir_xy[0] * self.wind_speed * 1.4 - p.vel[0]) * clamped_dt * 0.35;
                p.vel[1] += (self.wind_dir_xy[1] * self.wind_speed * 1.4 - p.vel[1]) * clamped_dt * 0.35;
            }
            p.world_pos[0] += _f64(p.vel[0] * clamped_dt);
            p.world_pos[1] += _f64(p.vel[1] * clamped_dt);
            p.world_pos[2] += _f64(p.vel[2] * clamped_dt);
            p_idx += 1;
        }

        // 7. Alpine weather transitions, wind vector, and sheltered precipitation particles.
        self.stepWeather(world, player_world_pos, clamped_dt);

        // 8. Lazy passive trap evaluation every 2.0 s (works even 2 km away in unloaded chunks!).
        self.trap_eval_accum += clamped_dt;
        if (self.trap_eval_accum >= 2.0 and !self.is_guest) {
            self.trap_eval_accum = 0.0;
            var players_m: [1 + entities_fx.max_remote_hikers][3]f64 = undefined;
            players_m[0] = player_world_pos;
            @memcpy(players_m[1..][0..self.other_count], self.others_m[0..self.other_count]);
            self.stepTraps(worldTimeSec(world.world_time_ticks), players_m[0 .. 1 + self.other_count]);
        }

        // 9. What the hiker needs, and the warmth of the fires.
        const clock: BackcountryClock = evaluateBackcountryClock(world.world_time_ticks);
        self.stepVitals(world, phys_world, clock, player_world_pos, creative_mode, clamped_dt);
    }

    /// Advance alpine weather smoothly across bluebird, valley mist, mountain rain, and high snow,
    /// updating `rain_intensity`, `wind_speed`, `wind_dir_xy`, and emitting sheltered rain/snow.
    pub fn stepWeather(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        player_world_pos: [3]f64,
        dt: f32,
    ) void {
        const clamped_dt: f32 = clamp(dt, 0.0, 1.0);
        if (!self.is_guest) {
            self.weather.next_change_sec -= clamped_dt;
            if (self.weather.next_change_sec <= 0.0) {
                self.weather.kind = self.weather.target_kind;
                self.weather.transition_t = 0.0;
                const roll: f32 = self.nextRand01();
                self.weather.target_kind = if (roll < 0.52)
                    .bluebird
                else if (roll < 0.72)
                    .valley_mist
                else if (roll < 0.90)
                    .mountain_rain
                else
                    .alpine_snow;
                self.weather.next_change_sec = 210.0 + self.nextRand01() * 240.0;
            }
            if (self.weather.kind != self.weather.target_kind) {
                self.weather.transition_t = clamp01(self.weather.transition_t + clamped_dt / 32.0);
                if (self.weather.transition_t >= 1.0) {
                    self.weather.kind = self.weather.target_kind;
                    self.weather.transition_t = 0.0;
                }
            }
        }

        const cur_precip: f32 = self.weather.kind.precipTarget();
        const nxt_precip: f32 = self.weather.target_kind.precipTarget();
        const precip: f32 = mixF32(cur_precip, nxt_precip, self.weather.transition_t);

        const cur_wind: f32 = self.weather.kind.windTarget();
        const nxt_wind: f32 = self.weather.target_kind.windTarget();
        const base_wind: f32 = mixF32(cur_wind, nxt_wind, self.weather.transition_t);
        const cur_mist: f32 = self.weather.kind.mistTarget();
        const nxt_mist: f32 = self.weather.target_kind.mistTarget();
        self.weather.mist_intensity = mixF32(cur_mist, nxt_mist, self.weather.transition_t);

        // High altitude (z > 62 m) or alpine_snow turns precipitation into crisp dry snow instead of rain.
        const is_high_alpine: bool = player_world_pos[2] > 62.0;
        const snow_mode: bool = is_high_alpine or
            self.weather.kind == .alpine_snow or
            (self.weather.target_kind == .alpine_snow and self.weather.transition_t > 0.5);
        const target_rain: f32 = if (snow_mode) 0.0 else precip;
        const target_snow: f32 = if (snow_mode) precip else 0.0;
        const alpha: f32 = clamp01(clamped_dt * 1.4);
        self.rain_intensity += (target_rain - self.rain_intensity) * alpha;
        self.weather.snow_intensity += (target_snow - self.weather.snow_intensity) * alpha;

        // Slowly meandering ridge wind direction.
        self.weather.wind_angle_rad += sinRad(self.sim_time_sec * 0.07) * 0.05 * clamped_dt;
        self.wind_dir_xy = .{ cosRad(self.weather.wind_angle_rad), sinRad(self.weather.wind_angle_rad) };
        const gust: f32 = 0.85 + 0.25 * sinRad(self.sim_time_sec * 0.55);
        self.wind_speed = clamp(base_wind * gust, 0.12, 1.65);

        // Emit falling rain streaks or drifting snowflakes around the player (respecting overhangs!).
        const active_precip: f32 = @max(self.rain_intensity, self.weather.snow_intensity);
        if (active_precip > 0.08) {
            self.weather_particle_accum += clamped_dt * active_precip * 42.0;
            while (self.weather_particle_accum >= 1.0) {
                self.weather_particle_accum -= 1.0;
                const ox: f64 = _f64((self.nextRand01() - 0.5) * 24.0);
                const oy: f64 = _f64((self.nextRand01() - 0.5) * 24.0);
                const oz: f64 = _f64(5.0 + self.nextRand01() * 6.5);
                const spawn_w: [3]f64 = .{
                    player_world_pos[0] + ox,
                    player_world_pos[1] + oy,
                    player_world_pos[2] + oz,
                };
                if (computeOverheadShelter(world, spawn_w) >= 0.45) {
                    continue;
                }
                if (self.weather.snow_intensity >= self.rain_intensity) {
                    self.emitParticle(.{
                        .kind = .snow,
                        .world_pos = spawn_w,
                        .vel = .{
                            self.wind_dir_xy[0] * self.wind_speed * 1.6,
                            self.wind_dir_xy[1] * self.wind_speed * 1.6,
                            -1.6 - self.nextRand01() * 0.6,
                        },
                        .max_age = 3.8,
                        .size = 0.026 + self.nextRand01() * 0.016,
                    });
                } else {
                    self.emitParticle(.{
                        .kind = .rain,
                        .world_pos = spawn_w,
                        .vel = .{
                            self.wind_dir_xy[0] * self.wind_speed * 2.2,
                            self.wind_dir_xy[1] * self.wind_speed * 2.2,
                            -12.5,
                        },
                        .max_age = 0.85,
                        .size = 0.012,
                    });
                }
            }
        }
    }

    /// Evaluate all passive traps using world-clock timestamps regardless of chunk residency!
    /// Lazily updates `64x64 m` `EcoCellState` depletion and multi-day valley recovery.
    pub fn stepTraps(
        self: *BackcountryState,
        world_time_sec: f64,
        player_positions: []const [3]f64,
    ) void {
        for (self.traps.items) |*trap| {
            if (trap.state != .set or world_time_sec < trap.next_eval_time_sec) {
                continue;
            }
            const trap_m: [3]f64 = voxel.middleOf(trap.world_pos);
            const min_clear_m: f64 = if (trap.kind == .rabbit_snare) 24.0 else 18.0;
            const min_clear_sq: f64 = min_clear_m * min_clear_m;

            var player_too_close: bool = false;
            for (player_positions) |pp| {
                const dx: f64 = pp[0] - trap_m[0];
                const dy: f64 = pp[1] - trap_m[1];
                if (dx * dx + dy * dy < min_clear_sq) {
                    player_too_close = true;
                    break;
                }
            }
            if (player_too_close) {
                trap.next_eval_time_sec = world_time_sec + 45.0;
                continue;
            }

            // Lazily recover 64x64 m valley ecology (+0.18 yield per 20-minute day untouched).
            const cell_width: i32 = 64 * voxel.blocks_per_m;
            const cell_key: [2]i32 = .{
                @divFloor(trap.world_pos[0], cell_width),
                @divFloor(trap.world_pos[1], cell_width),
            };
            var cell: EcoCellState = self.eco_cells.get(cell_key) orelse .{
                .yield_factor = 1.0,
                .last_update_sec = world_time_sec,
            };
            const elapsed_sec: f64 = @max(0.0, world_time_sec - cell.last_update_sec);
            const elapsed_days: f32 = @floatCast(elapsed_sec / 1200.0);
            cell.yield_factor = @min(1.0, cell.yield_factor + 0.18 * elapsed_days);
            cell.last_update_sec = world_time_sec;

            const time_sec_u64: u64 = @trunc(@max(0.0, world_time_sec));
            const roll: f32 = hashUnitF32(
                self.world_seed ^
                    (@as(u64, trap.id) *% 0x9E37_79B1) ^
                    time_sec_u64,
            );
            const p_catch: f32 = clamp01(trap.habitat_score * cell.yield_factor * 0.44);
            if (roll < p_catch) {
                trap.state = .caught;
                cell.yield_factor = @max(0.15, cell.yield_factor - 0.22);
            } else if (roll < p_catch + 0.08) {
                trap.state = .sprung_empty;
            } else {
                trap.next_eval_time_sec = world_time_sec + 90.0 + _f64(self.nextRand01() * 60.0);
            }
            self.eco_cells.put(self.allocator, cell_key, cell) catch |err| {
                std.log.warn("cubyz backcountry eco_cells update failed: {s}", .{@errorName(err)});
            };
        }
    }

    /// Whether a Rabbit Snare can stand on `base_block`: on a solid grass/dirt/snow top face, a meter from any other
    /// trap.
    pub fn canSetSnare(
        self: *const BackcountryState,
        world: *const world_sim.ServerWorld,
        base_block: [3]i32,
        normal: [3]i32,
    ) bool {
        if (self.traps.items.len >= max_traps or normal[2] <= 0) {
            return false;
        }
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const ground: voxel.Block = world.getLoadedBlock(base_block[0], base_block[1], base_block[2]) orelse
            return false;
        if (ground.typ != bb.grass and ground.typ != bb.flower_meadow and
            ground.typ != bb.dirt and ground.typ != bb.snow)
        {
            return false;
        }
        const trap_pos: [3]i32 = .{ base_block[0], base_block[1], base_block[2] + 1 };
        const above: voxel.Block = world.getLoadedBlock(trap_pos[0], trap_pos[1], trap_pos[2]) orelse return false;
        return above.isAir() and !self.isTrapNear(trap_pos);
    }

    /// Place a woodland Rabbit Snare where one can stand (`canSetSnare`), caching habitat score once.
    pub fn placeRabbitSnare(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        base_block: [3]i32,
        normal: [3]i32,
        facing_yaw: f32,
        world_time_sec: f64,
        owner_peer_id: u32,
    ) bool {
        if (!self.canSetSnare(world, base_block, normal)) {
            return false;
        }
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const trap_pos: [3]i32 = .{ base_block[0], base_block[1], base_block[2] + 1 };

        // Rabbits like trees, something to hide under, and grass, within three meters and a half of the trap.
        const reach: i32 = 10;
        const side: usize = 2 * reach + 1;
        var is_trunk: [side][side]bool = @splat(@splat(false));
        var trunk_count: u32 = 0;
        var cover_count: u32 = 0;
        var grass_count: u32 = 0;
        for (0..side * side) |which| {
            const column_x: usize = which / side;
            const column_y: usize = which % side;
            // From a meter above the trap down to the ground, a meter below it at most.
            var is_covered: bool = false;
            var z: i32 = trap_pos[2] + voxel.blocks_per_m;
            while (z >= trap_pos[2] - voxel.blocks_per_m) : (z -= 1) {
                const found: voxel.Block = world.getLoadedBlock(
                    trap_pos[0] + _i32(column_x) - reach,
                    trap_pos[1] + _i32(column_y) - reach,
                    z,
                ) orelse continue;
                if (found.isAir() or bb.isGrowth(found.typ)) {
                    is_covered = is_covered or !found.isAir();
                    continue;
                }
                is_trunk[column_x][column_y] = bb.isTrunk(found.typ);
                const is_grassy: bool = found.typ == bb.grass or
                    found.typ == bb.flower_meadow or
                    found.typ == bb.dirt;
                grass_count += @intFromBool(is_grassy);
                break;
            }
            cover_count += @intFromBool(is_covered);
            // However thick a trunk is, only one of its blocks has no other to the west or to the south.
            const has_more_west: bool = column_x > 0 and is_trunk[column_x - 1][column_y];
            const has_more_south: bool = column_y > 0 and is_trunk[column_x][column_y - 1];
            trunk_count += @intFromBool(is_trunk[column_x][column_y] and !has_more_west and !has_more_south);
        }
        const cover_m2: f32 = _f32(cover_count) * voxel.block_m * voxel.block_m;
        const grass_m2: f32 = _f32(grass_count) * voxel.block_m * voxel.block_m;
        const score: f32 = clamp(
            0.30 + _f32(@min(trunk_count, 4)) * 0.14 + @min(cover_m2, 2.0) * 0.14 + @min(grass_m2, 20.0) * 0.008,
            0.18,
            1.0,
        );

        const id: u32 = self.next_trap_id;
        self.next_trap_id += 1;
        self.traps.append(self.allocator, .{
            .id = id,
            .kind = .rabbit_snare,
            .world_pos = trap_pos,
            .facing_yaw = facing_yaw,
            .state = .set,
            .habitat_score = score,
            .placed_time_sec = world_time_sec,
            .next_eval_time_sec = world_time_sec + 120.0 + _f64(self.nextRand01() * 80.0),
            .owner_peer_id = owner_peer_id,
        }) catch return false;
        return true;
    }

    /// Whether a trap is set less than a meter from `trap_pos` along every axis.
    fn isTrapNear(self: *const BackcountryState, trap_pos: [3]i32) bool {
        for (self.traps.items) |existing| {
            var is_near: bool = true;
            for (existing.world_pos, trap_pos) |there, here| {
                is_near = is_near and there - here < voxel.blocks_per_m and here - there < voxel.blocks_per_m;
            }
            if (is_near) {
                return true;
            }
        }
        return false;
    }

    /// Where a Wicker Fish Trap comes to lie that is let go where the player aims: on the solid bed of a shallow
    /// stream/lake, a meter from any other trap. Null where it cannot.
    pub fn fishTrapPlace(
        self: *const BackcountryState,
        world: *const world_sim.ServerWorld,
        hit_block: [3]i32,
        place_block: [3]i32,
    ) ?[3]i32 {
        if (self.traps.items.len >= max_traps) {
            return null;
        }
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const hit_blk: voxel.Block = world.getLoadedBlock(hit_block[0], hit_block[1], hit_block[2]) orelse
            return null;
        const place_blk: voxel.Block = world.getLoadedBlock(place_block[0], place_block[1], place_block[2]) orelse
            voxel.Block.air;

        // Accept aiming directly at a submerged riverbed (place_block is water) OR directly at water.
        var trap_pos: [3]i32 = if (place_blk.typ == bb.water)
            place_block
        else if (hit_blk.typ == bb.water)
            hit_block
        else
            return null;

        // It sinks to the bed, through a meter of water at most.
        var bed_blk: voxel.Block = .air;
        for (0..voxel.blocks_per_m) |_| {
            bed_blk = world.getLoadedBlock(trap_pos[0], trap_pos[1], trap_pos[2] - 1) orelse return null;
            if (bed_blk.typ != bb.water) {
                break;
            }
            trap_pos[2] -= 1;
        }
        const bed_spec: voxel.BlockSpec = world.block_registry.blockSpec(bed_blk.typ);
        return if (!bed_spec.collides or bed_spec.is_fluid or self.isTrapNear(trap_pos)) null else trap_pos;
    }

    /// Submerge a Wicker Fish Trap where one can lie (`fishTrapPlace`).
    pub fn placeFishTrap(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        hit_block: [3]i32,
        place_block: [3]i32,
        facing_yaw: f32,
        world_time_sec: f64,
        owner_peer_id: u32,
    ) bool {
        const trap_pos: [3]i32 = self.fishTrapPlace(world, hit_block, place_block) orelse return false;
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const bed_blk: voxel.Block = world.getLoadedBlock(trap_pos[0], trap_pos[1], trap_pos[2] - 1) orelse
            return false;

        const score: f32 = if (bed_blk.typ == bb.river_pebbles)
            0.92
        else if (bed_blk.typ == bb.sand or bed_blk.typ == bb.dirt)
            0.66
        else
            0.48;

        const id: u32 = self.next_trap_id;
        self.next_trap_id += 1;
        self.traps.append(self.allocator, .{
            .id = id,
            .kind = .fish_trap,
            .world_pos = trap_pos,
            .facing_yaw = facing_yaw,
            .state = .set,
            .habitat_score = score,
            .placed_time_sec = world_time_sec,
            .next_eval_time_sec = world_time_sec + 110.0 + _f64(self.nextRand01() * 80.0),
            .owner_peer_id = owner_peer_id,
        }) catch return false;
        return true;
    }

    /// Find the closest passive trap along the player eye ray within `max_dist` meters.
    pub fn pickTrapNearRay(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        max_dist: f32,
    ) ?usize {
        const eye_w: [3]f64 = phys_world.eyePositionWorldF64();
        const look: Vec3 = phys_world.lookForward();
        var best_idx: ?usize = null;
        var best_t: f32 = max_dist;
        for (self.traps.items, 0..) |trap, idx| {
            const floor_m: [3]f64 = voxel.floorOf(trap.world_pos);
            const tx: f32 = @floatCast(floor_m[0] - eye_w[0]);
            const ty: f32 = @floatCast(floor_m[1] - eye_w[1]);
            const tz: f32 = @floatCast(floor_m[2] + 0.30 - eye_w[2]);
            const proj: f32 = tx * look[0] + ty * look[1] + tz * look[2];
            if (proj <= 0.15 or proj >= best_t) {
                continue;
            }
            const px: f32 = tx - look[0] * proj;
            const py: f32 = ty - look[1] * proj;
            const pz: f32 = tz - look[2] * proj;
            if (px * px + py * py + pz * pz <= 0.45 * 0.45) {
                best_t = proj;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    /// Tie a fluttering cloth trail flag onto a side face (`+X/-X/+Y/-Y`) of a tree trunk,
    /// or re-color an existing flag already tied on that same face within 1 m vertically.
    pub fn placeTrailFlag(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        trunk_block: [3]i32,
        normal: [3]i32,
        day_number: u16,
    ) PlaceFlagOutcome {
        const blk: voxel.Block = world.getLoadedBlock(trunk_block[0], trunk_block[1], trunk_block[2]) orelse
            return .none;
        if (!isFlagHostBlock(world.block_registry, blk.typ)) {
            return .none;
        }
        // Only tie flags around horizontal bark side faces (not top/bottom cross-section cuts).
        const face: voxel.Neighbor = if (normal[0] > 0)
            .pos_x
        else if (normal[0] < 0)
            .neg_x
        else if (normal[1] > 0)
            .pos_y
        else if (normal[1] < 0)
            .neg_y
        else
            return .none;

        // Avoid duplicate flags on the same side of a trunk within a meter of its height (allow re-coloring in place!).
        const trunk: voxel.BlockBox = trunkAround(world, trunk_block);
        for (self.trail_flags.items) |*flag| {
            var nearby: voxel.BlockBox = flag.trunk;
            nearby.low[2] -= voxel.blocks_per_m - 1;
            nearby.high[2] += voxel.blocks_per_m - 1;
            if (flag.face == face and nearby.meets(trunk)) {
                flag.color = self.active_flag_color;
                return .recolored;
            }
        }
        if (self.trail_flags.items.len >= max_trail_flags) {
            return .none;
        }
        const id: u32 = self.next_flag_id;
        self.next_flag_id += 1;
        self.trail_flags.append(self.allocator, .{
            .id = id,
            .trunk = trunk,
            .face = face,
            .color = self.active_flag_color,
            .placed_day = day_number,
        }) catch return .none;
        return .placed;
    }

    /// Remove and return count of any trail flags whose tree trunk loses a block of `box`.
    pub fn removeFlagsIn(self: *BackcountryState, box: voxel.BlockBox) u16 {
        var removed: u16 = 0;
        var idx: usize = 0;
        while (idx < self.trail_flags.items.len) {
            if (self.trail_flags.items[idx].trunk.meets(box)) {
                _ = self.trail_flags.swapRemove(idx);
                removed += 1;
            } else {
                idx += 1;
            }
        }
        return removed;
    }

    /// Find the closest trail flag near the player's eye look ray within `max_reach` meters.
    pub fn pickTrailFlagNearRay(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        max_reach: f32,
    ) ?usize {
        const eye_w: [3]f64 = phys_world.eyePositionWorldF64();
        const look: Vec3 = phys_world.lookForward();
        var best_idx: ?usize = null;
        var best_t: f32 = max_reach;

        for (self.trail_flags.items, 0..) |flag, idx| {
            const delta: [3]i32 = flag.face.delta();
            const trunk_m: [3]f64 = flag.trunk.middle();
            const reach_m: [2]f32 = flag.trunkReach();
            const fx: f64 = trunk_m[0] + _f64(delta[0]) * _f64(reach_m[0] + 0.06);
            const fy: f64 = trunk_m[1] + _f64(delta[1]) * _f64(reach_m[1] + 0.06);
            const fz: f64 = trunk_m[2] - 0.11;
            const to_x: f32 = @floatCast(fx - eye_w[0]);
            const to_y: f32 = @floatCast(fy - eye_w[1]);
            const to_z: f32 = @floatCast(fz - eye_w[2]);
            const t: f32 = to_x * look[0] + to_y * look[1] + to_z * look[2];
            if (t < 0.2 or t > best_t) {
                continue;
            }
            const px: f32 = to_x - look[0] * t;
            const py: f32 = to_y - look[1] * t;
            const pz: f32 = to_z - look[2] * t;
            if (px * px + py * py + pz * pz <= 0.34 * 0.34) {
                best_t = t;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    /// Stack 1..5 tapered alpine stones on top of a solid ridge/ground block to build a cairn. A stone laid down within
    /// three quarters of a meter of a cairn goes on top of it.
    pub fn placeOrStackCairn(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        base_block: [3]i32,
    ) bool {
        const support: voxel.Block = world.getLoadedBlock(base_block[0], base_block[1], base_block[2]) orelse
            return false;
        const spec: voxel.BlockSpec = world.block_registry.blockSpec(support.typ);
        if (!spec.collides or spec.is_fluid) {
            return false;
        }
        const above: voxel.Block = world.getLoadedBlock(base_block[0], base_block[1], base_block[2] + 1) orelse
            voxel.Block.air;
        if (!above.isAir()) {
            return false;
        }
        const base_m: [3]f64 = voxel.middleOf(base_block);
        for (self.stone_cairns.items) |*cairn| {
            const cairn_m: [3]f64 = voxel.middleOf(cairn.base_block);
            const dx: f64 = cairn_m[0] - base_m[0];
            const dy: f64 = cairn_m[1] - base_m[1];
            if (dx * dx + dy * dy < 0.75 * 0.75 and @abs(cairn_m[2] - base_m[2]) < 0.75) {
                if (cairn.stone_count >= 5) {
                    return false;
                }
                cairn.stone_count += 1;
                return true;
            }
        }
        if (self.stone_cairns.items.len >= max_stone_cairns) {
            return false;
        }
        const id: u32 = self.next_cairn_id;
        self.next_cairn_id += 1;
        self.stone_cairns.append(self.allocator, .{
            .id = id,
            .base_block = base_block,
            .stone_count = 1,
        }) catch return false;
        return true;
    }

    /// Takes out of this world what a player took, here or in another game: it may be gone already, or be strewn wood
    /// that this game has yet to put down. A trap that had caught something or was sprung is set again.
    pub fn takeOut(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        taken: Taken,
        world_sec: f64,
    ) void {
        switch (taken) {
            .wood => |named| {
                self.noteGathered(named);
                if (self.findSameWood(named)) |index| {
                    removeWoodBody(phys_world, self.firewoods.swapRemove(index));
                }
            },
            .food => |cook_id| if (self.findFoodIndexById(cook_id)) |index| {
                _ = phys_world.removeDynamicBodyById(self.cooking_bodies.swapRemove(index).phys_entity_id);
            },
            .trap => |found| for (self.traps.items, 0..) |*trap, index| {
                if (!eql(i32, &trap.world_pos, &found.world_pos)) {
                    continue;
                }
                switch (found.state) {
                    .set => _ = self.traps.swapRemove(index),
                    .caught => {
                        trap.state = .set;
                        trap.next_eval_time_sec = world_sec + 110.0 + _f64(self.nextRand01() * 80.0);
                    },
                    .sprung_empty => {
                        trap.state = .set;
                        trap.next_eval_time_sec = world_sec + 100.0 + _f64(self.nextRand01() * 70.0);
                    },
                }
                return;
            },
            .flag => |untied| for (self.trail_flags.items, 0..) |flag, index| {
                if (flag.face == untied.face and eql(i32, &flag.trunk.low, &untied.trunk_low)) {
                    _ = self.trail_flags.swapRemove(index);
                    return;
                }
            },
            .stone => |net_id| {
                _ = phys_world.removeDynamicBodyByNetId(net_id);
            },
        }
    }

    /// Pick up targeted firewood, river stone, cooking food, trail flag, or forage a wild berry bush. The bush itself
    /// is left to the caller: `out_stripped_bush` is the edit that takes it out of the world. `out_taken` is what the
    /// other games in this world have to know of.
    pub fn interactWithTarget(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        player_inventory: *items.Inventory,
        target_block: ?physics.BlockRayTarget,
        target_entity: ?physics.EntityRayHit,
        out_stripped_bush: *?world_sim.Edit,
        out_taken: *?Taken,
    ) InteractOutcome {
        const bi: items.BuiltInItems = item_registry.built_ins;
        const world_sec: f64 = worldTimeSec(world.world_time_ticks);
        out_stripped_bush.* = null;
        out_taken.* = null;

        // 1. Dynamic physics entity pickup (firewood, cooking food, river stone) within the hands' reach.
        if (target_entity) |hit| {
            if (hit.distance <= physics.hands_reach) {
                if (hit.kind.isFirewood()) {
                    if (self.findWoodIndexByPhysId(hit.entity_id)) |w_idx| {
                        const wood: FirewoodRecord = self.firewoods.items[w_idx];
                        if (self.isWoodTooHotToPickup(wood.wood_id)) {
                            return .too_hot_to_pickup;
                        }
                        const item_id: items.ItemId = wood.size.itemId(bi);
                        if (player_inventory.insertStack(item_registry, .fromBaseItem(item_id, 1)) != 0) {
                            return .inventory_full;
                        }
                        const taken: Taken = .{ .wood = wood };
                        out_taken.* = taken;
                        self.takeOut(phys_world, taken, world_sec);
                        return .{
                            .picked_up_item = .{ .item_id = item_id, .count = 1, .label = wood.size.displayName() },
                        };
                    }
                } else if (hit.kind == .cooking_food) {
                    if (self.findCookingIndexByPhysId(hit.entity_id)) |c_idx| {
                        const rec: CookingRecord = self.cooking_bodies.items[c_idx];
                        const item_id: items.ItemId = rec.pickupItemId(bi);
                        if (player_inventory.insertStack(item_registry, .fromBaseItem(item_id, 1)) != 0) {
                            return .inventory_full;
                        }
                        const taken: Taken = .{ .food = rec.cook_id };
                        out_taken.* = taken;
                        self.takeOut(phys_world, taken, world_sec);
                        return .{ .picked_up_item = .{ .item_id = item_id, .count = 1, .label = rec.displayName() } };
                    }
                } else if (hit.kind == .hearth_stone) {
                    if (player_inventory.insertStack(item_registry, .fromBaseItem(bi.river_stone, 1)) != 0) {
                        return .inventory_full;
                    }
                    const net_id: u32 = phys_world.removeDynamicBodyByIdWithNetId(hit.entity_id);
                    if (net_id != 0) {
                        out_taken.* = .{ .stone = net_id };
                    }
                    return .{ .picked_up_item = .{ .item_id = bi.river_stone, .count = 1, .label = "River Stone" } };
                }
            }
        }

        // 2. Check / harvest / reset / pick up targeted passive trap within 3.8 m.
        if (self.pickTrapNearRay(phys_world, 3.8)) |trap_idx| {
            const trap: TrapEntry = self.traps.items[trap_idx];
            const taken: Taken = .{ .trap = .{ .world_pos = trap.world_pos, .state = trap.state } };
            if (trap.state == .caught) {
                const food_id: items.ItemId = if (trap.kind == .rabbit_snare) bi.raw_rabbit else bi.raw_trout;
                const label: []const u8 = if (trap.kind == .rabbit_snare) "Raw Rabbit" else "Raw Brook Trout";
                if (player_inventory.insertStack(item_registry, .fromBaseItem(food_id, 1)) != 0) {
                    return .inventory_full;
                }
                out_taken.* = taken;
                self.takeOut(phys_world, taken, world_sec);
                return .{ .collected_trap_catch = .{ .kind = trap.kind, .item_id = food_id, .label = label } };
            } else if (trap.state == .sprung_empty) {
                out_taken.* = taken;
                self.takeOut(phys_world, taken, world_sec);
                return .{ .reset_trap = trap.kind };
            } else {
                const trap_item: items.ItemId = if (trap.kind == .rabbit_snare) bi.rabbit_snare else bi.fish_trap;
                const label: []const u8 = if (trap.kind == .rabbit_snare) "Rabbit Snare" else "Wicker Fish Trap";
                if (player_inventory.insertStack(item_registry, .fromBaseItem(trap_item, 1)) != 0) {
                    return .inventory_full;
                }
                out_taken.* = taken;
                self.takeOut(phys_world, taken, world_sec);
                return .{ .picked_up_item = .{ .item_id = trap_item, .count = 1, .label = label } };
            }
        }

        // 3. Untie targeted tree trail flag within 3.8 m.
        if (self.pickTrailFlagNearRay(phys_world, 3.8)) |flag_idx| {
            if (player_inventory.insertStack(item_registry, .fromBaseItem(bi.trail_flag, 1)) != 0) {
                return .inventory_full;
            }
            const flag: TrailFlag = self.trail_flags.items[flag_idx];
            const taken: Taken = .{ .flag = .{ .trunk_low = flag.trunk.low, .face = flag.face } };
            out_taken.* = taken;
            self.takeOut(phys_world, taken, world_sec);
            return .{ .picked_up_item = .{ .item_id = bi.trail_flag, .count = 1, .label = "Trail Flag" } };
        }

        // 4. Forage wild berry bush within 3.6 m.
        if (target_block) |tb| {
            if (tb.distance <= 3.6) {
                if (world.bushAt(tb.hit_block)) |bush| {
                    if (player_inventory.insertStack(item_registry, .fromBaseItem(bi.wild_berries, 2)) != 0) {
                        return .inventory_full;
                    }
                    out_stripped_bush.* = bush;
                    return .{ .picked_up_item = .{ .item_id = bi.wild_berries, .count = 2, .label = "Wild Berries" } };
                }
            }
        }
        return .none;
    }

    /// Build a short contextual crosshair prompt (empty string when nothing interactive is aimed at).
    pub fn buildInteractPrompt(
        self: *const BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        held_stack: items.ItemStack,
        target_block: ?physics.BlockRayTarget,
        target_entity: ?physics.EntityRayHit,
        out_buf: []u8,
    ) InteractPrompt {
        const bi: items.BuiltInItems = item_registry.built_ins;
        const held_id: ?items.ItemId = switch (held_stack.payload) {
            .base_item => |id| id,
            else => null,
        };

        if (target_entity) |hit| {
            if (hit.distance <= physics.hands_reach) {
                if (hit.kind.isFirewood()) {
                    if (self.findWoodIndexByPhysId(hit.entity_id)) |w_idx| {
                        const wood: FirewoodRecord = self.firewoods.items[w_idx];
                        if (held_id == bi.matches) {
                            return .{
                                .text = bufPrint(out_buf, "[LMB/RMB] Strike Match on {s}", .{
                                    wood.size.displayName(),
                                }) catch "Strike Match",
                                .has_e_action = true,
                            };
                        }
                        if (held_id == bi.bow_drill and wood.size == .twig) {
                            return .{ .text = "[Hold LMB] Spin Bow Drill on Dry Twig", .has_e_action = true };
                        }
                        if (self.isWoodTooHotToPickup(wood.wood_id)) {
                            return .{ .text = "Burning Wood (Too hot to pick up)", .has_e_action = false };
                        }
                        return .{
                            .text = bufPrint(out_buf, "[E] Pick up {s}", .{
                                wood.size.displayName(),
                            }) catch "Pick up",
                            .has_e_action = true,
                        };
                    }
                } else if (hit.kind == .cooking_food) {
                    if (self.findCookingIndexByPhysId(hit.entity_id)) |c_idx| {
                        const rec: CookingRecord = self.cooking_bodies.items[c_idx];
                        return .{
                            .text = bufPrint(out_buf, "[E] Pick up {s}", .{rec.displayName()}) catch "Pick up",
                            .has_e_action = true,
                        };
                    }
                } else if (hit.kind == .hearth_stone) {
                    return .{ .text = "[E] Pick up River Stone", .has_e_action = true };
                }
            }
        }

        if (self.pickTrapNearRay(phys_world, 3.8)) |trap_idx| {
            const trap: TrapEntry = self.traps.items[trap_idx];
            if (trap.state == .caught) {
                return .{
                    .text = if (trap.kind == .rabbit_snare)
                        "[E] Collect Wild Rabbit & Reset Snare"
                    else
                        "[E] Collect Brook Trout & Reset Fish Trap",
                    .has_e_action = true,
                };
            }
            if (trap.state == .sprung_empty) {
                return .{ .text = "[E] Reset Sprung Trap", .has_e_action = true };
            }
            return .{
                .text = if (trap.kind == .rabbit_snare)
                    "[E] Pick up Rabbit Snare"
                else
                    "[E] Pick up Wicker Fish Trap",
                .has_e_action = true,
            };
        }

        if (self.pickTrailFlagNearRay(phys_world, 3.8)) |flag_idx| {
            const flag: TrailFlag = self.trail_flags.items[flag_idx];
            return .{
                .text = bufPrint(out_buf, "[E] Untie {s} Trail Flag", .{flag.color.label()}) catch "Untie Flag",
                .has_e_action = true,
            };
        }

        if (target_block) |tb| {
            if (tb.distance <= 3.8) {
                const blk: voxel.Block = world.getLoadedBlock(tb.hit_block[0], tb.hit_block[1], tb.hit_block[2]) orelse
                    voxel.Block.air;
                if (blk.typ == world.block_registry.built_ins.berry_bush) {
                    return .{ .text = "[E] Forage Wild Berries", .has_e_action = true };
                }
                if (held_id == bi.trail_flag and isFlagHostBlock(world.block_registry, blk.typ) and tb.normal[2] == 0) {
                    return .{
                        .text = bufPrint(
                            out_buf,
                            "[Hold RMB] Tie {s} Trail Flag  ([R] Color)",
                            .{self.active_flag_color.label()},
                        ) catch "Tie Flag",
                        .has_e_action = false,
                    };
                }
                if (held_id == bi.river_stone and tb.normal[2] > 0) {
                    return .{ .text = "[RMB] Stack Stone Cairn / Drop Stone", .has_e_action = false };
                }
                if (held_id == bi.rabbit_snare and tb.normal[2] > 0) {
                    return .{ .text = "[Hold RMB] Set Rabbit Snare (Woodland Run)", .has_e_action = false };
                }
                if (held_id == bi.fish_trap) {
                    return .{ .text = "[Hold RMB] Set Wicker Fish Trap in Stream", .has_e_action = false };
                }
            }
        }

        if (held_id) |id| {
            if (id == bi.firewood_twig or id == bi.firewood_branch or id == bi.firewood_log) {
                const orient: []const u8 = if (self.drop_lengthwise) "Lengthwise" else "Crosswise";
                return .{
                    .text = bufPrint(
                        out_buf,
                        "[RMB] Drop {s}  ([R] {s})",
                        .{ item_registry.specOf(id).display_name, orient },
                    ) catch "Drop Firewood",
                    .has_e_action = false,
                };
            }
            if (id == bi.cooked_rabbit or id == bi.cooked_trout or id == bi.charred_meat or id == bi.wild_berries) {
                return .{
                    .text = bufPrint(out_buf, "[Hold RMB] Eat {s}", .{
                        item_registry.specOf(id).display_name,
                    }) catch "Eat",
                    .has_e_action = false,
                };
            }
            if (id == bi.raw_rabbit or id == bi.raw_trout) {
                return .{ .text = "[RMB] Place by Fire to Cook (or hold close)", .has_e_action = false };
            }
        }

        return .{ .text = "", .has_e_action = false };
    }

    /// Cluster active `FireElement`s into up to `8` flickering dynamic firelights ranked by
    /// `intensity / max(dist_to_camera^2, 1.0)` for Milestone B3's GPU firelight UBO (and B2 smoke).
    pub fn clusterFireLights(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        camera_local: Vec3,
        out_lights: *[max_clustered_fire_lights]ClusteredFireLight,
    ) usize {
        const max_buckets: usize = 16;
        const Bucket = struct {
            sum_x: f32 = 0.0,
            sum_y: f32 = 0.0,
            sum_z: f32 = 0.0,
            sum_w: f32 = 0.0,
            phase_acc: f32 = 0.0,
            count: u32 = 0,
        };
        var buckets: [max_buckets]Bucket = @splat(.{});
        var bucket_count: usize = 0;

        for (self.fire_elements) |elem| {
            if (!elem.active or elem.intensity < 0.06) {
                continue;
            }
            const fwp: [3]f64 = self.fireElementWorldPos(phys_world, elem) orelse continue;
            const lp: Vec = phys_world.worldToLocal(fwp);
            var matched: ?usize = null;
            var bi: usize = 0;
            while (bi < bucket_count) : (bi += 1) {
                const b: Bucket = buckets[bi];
                const inv_w: f32 = 1.0 / @max(b.sum_w, 0.001);
                const cx: f32 = b.sum_x * inv_w;
                const cy: f32 = b.sum_y * inv_w;
                const cz: f32 = b.sum_z * inv_w;
                const dx: f32 = lp[0] - cx;
                const dy: f32 = lp[1] - cy;
                const dz: f32 = lp[2] - cz;
                if (dx * dx + dy * dy + dz * dz <= 1.8 * 1.8) {
                    matched = bi;
                    break;
                }
            }
            const dst: usize = matched orelse blk: {
                if (bucket_count >= max_buckets) {
                    continue;
                }
                const next_i: usize = bucket_count;
                bucket_count += 1;
                break :blk next_i;
            };
            buckets[dst].sum_x += lp[0] * elem.intensity;
            buckets[dst].sum_y += lp[1] * elem.intensity;
            buckets[dst].sum_z += lp[2] * elem.intensity;
            buckets[dst].sum_w += elem.intensity;
            buckets[dst].phase_acc += elem.phase;
            buckets[dst].count += 1;
        }

        // Rank buckets by camera-weighted visual importance and emit top 8 with organic flicker.
        var used: [max_buckets]bool = @splat(false);
        var out_count: usize = 0;
        const t: f32 = self.sim_time_sec;

        while (out_count < max_clustered_fire_lights and out_count < bucket_count) {
            var best_idx: ?usize = null;
            var best_score: f32 = -1.0;
            var bi: usize = 0;
            while (bi < bucket_count) : (bi += 1) {
                if (used[bi] or buckets[bi].sum_w <= 0.0) {
                    continue;
                }
                const inv_w: f32 = 1.0 / buckets[bi].sum_w;
                const cx: f32 = buckets[bi].sum_x * inv_w;
                const cy: f32 = buckets[bi].sum_y * inv_w;
                const cz: f32 = buckets[bi].sum_z * inv_w;
                const dx: f32 = cx - camera_local[0];
                const dy: f32 = cy - camera_local[1];
                const dz: f32 = cz - camera_local[2];
                const score: f32 = buckets[bi].sum_w / @max(dx * dx + dy * dy + dz * dz, 1.0);
                if (score > best_score) {
                    best_score = score;
                    best_idx = bi;
                }
            }
            const pick: usize = best_idx orelse break;
            used[pick] = true;
            const b: Bucket = buckets[pick];
            const inv_w: f32 = 1.0 / b.sum_w;
            var cx: f32 = b.sum_x * inv_w;
            var cy: f32 = b.sum_y * inv_w;
            const cz: f32 = b.sum_z * inv_w + 0.14;
            const p: f32 = b.phase_acc / _f32(@max(b.count, 1));
            const flicker: f32 = 1.0 +
                0.09 * sinRad(13.1 * t + p) +
                0.06 * sinRad(21.7 * t + 2.0 * p) +
                0.04 * sinRad(37.3 * t);
            // Tiny +/-0.05 m horizontal center dance on light #0 makes pine trunk shadows dance!
            if (out_count == 0) {
                cx += sinRad(11.3 * t + p) * 0.045;
                cy += cosRad(14.7 * t + p) * 0.045;
            }
            const radius: f32 = clamp(5.5 + sqrt(b.sum_w) * 3.4, 5.5, 14.0);
            const intensity: f32 = clamp(sqrt(b.sum_w) * 1.15 * flicker, 0.25, 3.5);
            out_lights[out_count] = .{
                .local_pos = .{ cx, cy, cz },
                .radius_m = radius,
                .color_rgb = .{ 1.0, 0.46, 0.14 },
                .intensity = intensity,
            };
            out_count += 1;
        }
        return out_count;
    }

    /// Tier 1 (Guaranteed) too: THE TRAIL FLAGS within 96 m, each a band around its trunk and two tails of cloth in
    /// the wind, seen by moonlight. Where the trunk is drawn round (`round_trunks`), the band is a ring on its bark,
    /// written to `out_bands` (`trunk_shape.packBand`); on square wood it is a box. Returns how many rings it wrote.
    pub fn emitTrailFlags(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        round_trunks: trunk_shape.RoundTrunks,
        out_bands: []Vec,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) usize {
        const player_w: [3]f64 = phys_world.worldPositionF64();
        var band_count: usize = 0;
        for (self.trail_flags.items) |flag| {
            if (io_count.* + 3 > out_boxes.len) {
                break;
            }
            const trunk_m: [3]f64 = flag.trunk.middle();
            const reach_m: [2]f32 = flag.trunkReach();
            const dx: f64 = trunk_m[0] - player_w[0];
            const dy: f64 = trunk_m[1] - player_w[1];
            if (dx * dx + dy * dy > 96.0 * 96.0) {
                continue;
            }
            const local: Vec = phys_world.worldToLocal(trunk_m);
            const rgb: [3]f32 = flag.color.rgb();
            const delta: [3]i32 = flag.face.delta();
            const out_x: f32 = _f32(delta[0]);
            const out_y: f32 = _f32(delta[1]);
            var surface_m: f32 = if (delta[0] != 0) reach_m[0] else reach_m[1];

            const has_room: bool = (band_count + 1) * 2 <= out_bands.len;
            const is_square: bool = reach_m[0] == reach_m[1];
            const bark: ?trunk_shape.Trunk =
                if (has_room and is_square) round_trunks.at(local[0], local[1], local[2], reach_m[0]) else null;
            if (bark) |trunk| {
                const height: f32 = local[2] - trunk.bottom_z;
                out_bands[band_count * 2 ..][0..2].* = trunk_shape.packBand(trunk, height, rgb);
                band_count += 1;
                surface_m = trunk.flatRadius(atan2Rad(out_y, out_x), height);
            } else {
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                    .{ local[0], local[1], local[2] },
                    .{ reach_m[0] + 0.025, reach_m[1] + 0.025, trunk_shape.band_half_height_m },
                    0.0,
                    0.0,
                    rgb,
                    -1.0,
                    0.22,
                );
                io_count.* += 1;
            }

            // The two tails hang side by side from the band, on the side of the knot.
            const phase: f32 = _f32(flag.id % 64) * 0.41;
            for ([_]FlagTail{ .long, .short }) |tail| {
                const flutter: f32 = tail.flutterAt(self.sim_time_sec, self.wind_speed, phase);
                const shape: FlagTail.Shape = tail.shape();
                // Its top is held at the band; it swings on that, always away from the bark.
                const lift: f32 = tail_least_lift + 0.5 * (1.0 + flutter) * tail_most_swing;
                const from_bark_m: f32 = trunk_shape.band_bulge_m + 0.012 + shape.half_length_m * sinRad(lift);
                const from_middle_m: f32 = surface_m + from_bark_m;
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                    .{
                        local[0] + out_x * from_middle_m - out_y * shape.aside_m,
                        local[1] + out_y * from_middle_m + out_x * shape.aside_m,
                        local[2] - shape.half_length_m * cosRad(lift),
                    },
                    .{ shape.half_width_m, 0.005, shape.half_length_m },
                    atan2Rad(-out_x, out_y) + flutter * 0.16,
                    lift,
                    rgb,
                    -1.0,
                    0.22,
                );
                io_count.* += 1;
            }
        }
        return band_count;
    }

    /// Tier 1 (Guaranteed): physical firewood (with live char darkening & glowing ember crusts),
    /// cooking food (raw -> golden -> charred), and alpine stone cairns.
    pub fn emitTier1Boxes(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const player_w: [3]f64 = phys_world.worldPositionF64();
        const bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.spruce_bark));
        const oak_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));
        const pebble_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.river_pebbles));

        // 1. Live firewood rigid bodies (visual proportions + char darkening + glowing ember crust), and of the dormant
        // ones those that burn: a fire shows from afar.
        for (self.firewoods.items) |wood| {
            if (io_count.* >= out_boxes.len) {
                break;
            }
            if (wood.dormant and !self.isWoodTooHotToPickup(wood.wood_id)) {
                continue;
            }
            const lp: Vec = phys_world.worldToLocal(wood.world_pos);
            const vis_half: [3]f32 = wood.size.visualHalfExtents();
            // Thin slightly as fuel burns down so a dying fire looks visibly consumed.
            const fuel_frac: f32 = clamp(wood.fuel_sec / @max(wood.max_fuel_sec, 1.0), 0.25, 1.0);
            const thin_scale: f32 = 0.65 + 0.35 * fuel_frac;
            const half: [3]f32 = .{ vis_half[0], vis_half[1] * thin_scale, vis_half[2] * thin_scale };
            const q: [4]f32 = .{ wood.rot[0], wood.rot[1], wood.rot[2], wood.rot[3] };
            const char_t: f32 = wood.char_ratio;
            const bark_r: f32 = mixF32(0.76, 0.14, char_t);
            const bark_g: f32 = mixF32(0.58, 0.10, char_t);
            const bark_b: f32 = mixF32(0.40, 0.09, char_t);
            const layer: f32 = if (wood.size == .log) oak_layer else bark_layer;
            const glowing_crust: f32 = if (char_t > 0.35 and self.isWoodTooHotToPickup(wood.wood_id))
                (char_t - 0.35) * 1.4
            else
                0.0;
            const final_rgb: [3]f32 = if (glowing_crust > 0.05)
                .{ @min(1.0, bark_r + glowing_crust * 0.85), @min(1.0, bark_g + glowing_crust * 0.24), bark_b }
            else
                .{ bark_r, bark_g, bark_b };

            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuatEmissive(
                .{ lp[0], lp[1], lp[2] },
                half,
                q,
                final_rgb,
                layer,
                glowing_crust,
            );
            io_count.* += 1;
        }

        // 2. Dropped physical cooking food bodies (smooth color cue: pink/silver -> brown -> black).
        for (self.cooking_bodies.items) |rec| {
            if (io_count.* >= out_boxes.len) {
                break;
            }
            const lp: Vec = phys_world.worldToLocal(rec.world_pos);
            const q: [4]f32 = .{ rec.rot[0], rec.rot[1], rec.rot[2], rec.rot[3] };
            const p: f32 = rec.cook_progress;
            const rgb: [3]f32 = if (p >= 1.60)
                .{ 0.13, 0.11, 0.10 }
            else if (rec.kind == .rabbit) blk: {
                const t: f32 = clamp01(p);
                break :blk .{ mixF32(0.84, 0.64, t), mixF32(0.44, 0.34, t), mixF32(0.42, 0.15, t) };
            } else blk: {
                const t: f32 = clamp01(p);
                break :blk .{ mixF32(0.58, 0.78, t), mixF32(0.74, 0.56, t), mixF32(0.78, 0.26, t) };
            };
            const half: [3]f32 = if (rec.kind == .rabbit)
                .{ 0.095, 0.065, 0.044 }
            else
                .{ 0.130, 0.038, 0.042 };
            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                .{ lp[0], lp[1], lp[2] },
                half,
                q,
                rgb,
                -1.0,
            );
            io_count.* += 1;
        }

        // 3. Stacked Alpine Stone Cairns (1..5 tapered stones silhouetted along ridges).
        for (self.stone_cairns.items) |cairn| {
            if (io_count.* + cairn.stone_count > out_boxes.len) {
                break;
            }
            const foot_m: [3]f64 =
                voxel.floorOf(.{ cairn.base_block[0], cairn.base_block[1], cairn.base_block[2] + 1 });
            const dx: f64 = foot_m[0] - player_w[0];
            const dy: f64 = foot_m[1] - player_w[1];
            if (dx * dx + dy * dy > 160.0 * 160.0) {
                continue;
            }
            const foot: Vec = phys_world.worldToLocal(foot_m);
            var cur_z: f32 = foot[2];
            var s_idx: u8 = 0;
            while (s_idx < cairn.stone_count) : (s_idx += 1) {
                const frac: f32 = _f32(s_idx) / 4.0;
                const hw: f32 = mixF32(0.18, 0.075, frac);
                const hh: f32 = mixF32(0.085, 0.048, frac);
                const yaw: f32 = _f32((cairn.id +% s_idx) % 7) * 0.45;
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                    .{ foot[0], foot[1], cur_z + hh },
                    .{ hw, hw * 0.88, hh },
                    yaw,
                    0.0,
                    .{ 0.72 - frac * 0.08, 0.74 - frac * 0.08, 0.78 - frac * 0.06 },
                    pebble_layer,
                );
                io_count.* += 1;
                cur_z += hh * 1.92;
            }
        }

        // 5. Passive Traps within 96 m (woodland Rabbit Snares & submerged Wicker Fish Traps).
        for (self.traps.items) |trap| {
            if (io_count.* + 6 > out_boxes.len) {
                break;
            }
            const floor_m: [3]f64 = voxel.floorOf(trap.world_pos);
            const dx: f64 = floor_m[0] - player_w[0];
            const dy: f64 = floor_m[1] - player_w[1];
            if (dx * dx + dy * dy > 96.0 * 96.0) {
                continue;
            }
            const local: Vec = phys_world.worldToLocal(floor_m);
            const block_bottom: [3]f32 = .{ local[0], local[1], local[2] };
            // The trap faces the way the player who set it did, and all its parts turn with it as one piece.
            const basis: entities_fx.YawTrigBasis = .fromPlayerYaw(trap.facing_yaw);

            if (trap.kind == .rabbit_snare) {
                // Anchor hazel stake + spring sapling. Both lean in the plane of the snare, about its y axis: set, the
                // sapling is bent down to the noose; sprung, it has snapped up and pulled the noose into a cord.
                const sprung: bool = trap.state != .set;
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                    basis.place(block_bottom, .{ -0.24, 0.0, 0.28 }),
                    .{ 0.028, 0.028, 0.28 },
                    basis.quatWithLean(if (sprung) 0.06 else 0.34),
                    .{ 0.58, 0.42, 0.24 },
                    bark_layer,
                );
                io_count.* += 1;

                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromQuat(
                    basis.place(block_bottom, .{ -0.02, 0.0, if (sprung) 0.61 else 0.44 }),
                    .{ 0.24, 0.022, 0.022 },
                    basis.quatWithLean(if (sprung) -0.25 else 0.72),
                    .{ 0.64, 0.48, 0.28 },
                    bark_layer,
                );
                io_count.* += 1;

                // Hemp snare cord / noose loop.
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                    basis.place(block_bottom, .{ 0.14, 0.0, if (sprung) 0.48 else 0.20 }),
                    if (sprung) .{ 0.014, 0.014, 0.155 } else .{ 0.014, 0.095, 0.095 },
                    basis.yaw_rad,
                    0.0,
                    .{ 0.86, 0.78, 0.56 },
                    -1.0,
                );
                io_count.* += 1;

                if (trap.state == .caught) {
                    // Caught alpine snowshoe/cottontail rabbit body + head + white puff tail.
                    const bob: f32 = sinRad(self.sim_time_sec * 2.4 + _f32(trap.id)) * 0.015;
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        basis.place(block_bottom, .{ 0.14, 0.0, 0.24 + bob }),
                        .{ 0.14, 0.095, 0.095 },
                        basis.yaw_rad + 0.2,
                        0.0,
                        .{ 0.64, 0.56, 0.48 },
                        -1.0,
                    );
                    io_count.* += 1;
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        basis.place(block_bottom, .{ 0.26, 0.0, 0.30 + bob }),
                        .{ 0.068, 0.062, 0.062 },
                        basis.yaw_rad + 0.2,
                        0.0,
                        .{ 0.68, 0.60, 0.52 },
                        -1.0,
                    );
                    io_count.* += 1;
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        basis.place(block_bottom, .{ 0.01, 0.0, 0.24 + bob }),
                        .{ 0.036, 0.036, 0.036 },
                        basis.yaw_rad,
                        0.0,
                        .{ 0.94, 0.94, 0.96 },
                        -1.0,
                    );
                    io_count.* += 1;
                }
            } else {
                // Woven wicker fish trap basket submerged on river bed + two pinning river stones.
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                    basis.place(block_bottom, .{ 0.0, 0.0, 0.20 }),
                    .{ 0.34, 0.19, 0.18 },
                    basis.yaw_rad,
                    0.0,
                    .{ 0.68, 0.52, 0.28 },
                    oak_layer,
                );
                io_count.* += 1;
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                    basis.place(block_bottom, .{ -0.18, 0.22, 0.09 }),
                    .{ 0.10, 0.09, 0.075 },
                    basis.yaw_rad + 0.4,
                    0.0,
                    .{ 0.66, 0.70, 0.74 },
                    pebble_layer,
                );
                io_count.* += 1;
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                    basis.place(block_bottom, .{ 0.18, -0.22, 0.09 }),
                    .{ 0.10, 0.09, 0.075 },
                    basis.yaw_rad + 1.1,
                    0.0,
                    .{ 0.62, 0.66, 0.72 },
                    pebble_layer,
                );
                io_count.* += 1;

                if (trap.state == .caught) {
                    // Shimmering silver-speckled Brook Trout swimming inside the wicker basket!
                    const wiggle: f32 = sinRad(self.sim_time_sec * 7.5 + _f32(trap.id)) * 0.22;
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                        basis.place(block_bottom, .{ 0.0, 0.0, 0.22 }),
                        .{ 0.19, 0.048, 0.068 },
                        basis.yaw_rad + wiggle,
                        0.0,
                        .{ 0.64, 0.80, 0.86 },
                        -1.0,
                        0.28,
                    );
                    io_count.* += 1;
                }
            }
        }
    }

    /// Tier 2 (High Priority): flickering crossed HDR blooming flame tongues on every `FireElement`.
    pub fn emitTier2Flames(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const t: f32 = self.sim_time_sec;
        for (self.fire_elements) |elem| {
            if (!elem.active or elem.intensity < 0.06) {
                continue;
            }
            if (io_count.* + 2 > out_boxes.len) {
                break;
            }
            const fwp: [3]f64 = self.fireElementWorldPos(phys_world, elem) orelse continue;
            const lp: Vec = phys_world.worldToLocal(fwp);
            const flicker: f32 = 0.86 + 0.24 * sinRad(17.3 * t + elem.phase) + 0.12 * cosRad(29.1 * t + elem.phase);
            const h: f32 = (0.065 + elem.intensity * 0.20) * flicker;
            const w: f32 = (0.028 + elem.intensity * 0.045) * (0.92 + 0.12 * cosRad(13.7 * t + elem.phase));
            const lean_x: f32 = self.wind_dir_xy[0] * self.wind_speed * 0.08 * elem.intensity;
            const lean_y: f32 = self.wind_dir_xy[1] * self.wind_speed * 0.08 * elem.intensity;

            // Outer warm amber-orange flame tongue.
            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                .{ lp[0] + lean_x, lp[1] + lean_y, lp[2] + h * 0.75 },
                .{ w, w * 0.65, h },
                elem.phase + t * 2.2,
                lean_x * 2.0,
                .{ 1.0, 0.44, 0.08 },
                -1.0,
                2.6 + elem.intensity * 1.4,
            );
            io_count.* += 1;

            // Hot white-gold inner core tongue rotated 90 degrees for rich 3D volume.
            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                .{ lp[0] + lean_x * 0.5, lp[1] + lean_y * 0.5, lp[2] + h * 0.50 },
                .{ w * 0.58, w * 0.48, h * 0.64 },
                elem.phase + 1.5708 - t * 2.6,
                lean_y * 1.6,
                .{ 1.0, 0.90, 0.46 },
                -1.0,
                3.4 + elem.intensity * 1.6,
            );
            io_count.* += 1;
        }
    }

    /// Tier 3 (Best-Effort): HDR rising ember sparks, rain and snow. Never steals budget from Tier 1 or Tier 2.
    pub fn emitTier3Particles(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const origin: [3]i32 = phys_world.floating_origin;
        for (self.particles.items) |p| {
            if (io_count.* >= out_boxes.len) {
                break;
            }
            const life: f32 = clamp01(1.0 - p.age / @max(p.max_age, 0.01));
            const lx: f32 = @floatCast(p.world_pos[0] - _f64(origin[0]));
            const ly: f32 = @floatCast(p.world_pos[1] - _f64(origin[1]));
            const lz: f32 = @floatCast(p.world_pos[2] - _f64(origin[2]));

            switch (p.kind) {
                .spark => {
                    const s: f32 = p.size * (0.4 + 0.6 * life);
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                        .{ lx, ly, lz },
                        .{ s, s, s * 1.6 },
                        p.age * 9.0,
                        0.4,
                        .{ 1.0, 0.68, 0.18 },
                        -1.0,
                        4.5 * life,
                    );
                },
                .steam, .smoke, .breath => continue,
                .rain => {
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        .{ lx, ly, lz },
                        .{ 0.008, 0.008, 0.24 },
                        0.0,
                        0.12,
                        .{ 0.68, 0.78, 0.92 },
                        -1.0,
                    );
                },
                .snow => {
                    const s: f32 = p.size;
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        .{ lx, ly, lz },
                        .{ s, s, s * 0.65 },
                        p.age * 2.2,
                        p.age * 1.4,
                        .{ 0.94, 0.96, 1.00 },
                        -1.0,
                    );
                },
            }
            io_count.* += 1;
        }
    }

    /// Smoke, steam and breath: boxes one sees through, the farthest from `eye` first, because they are drawn one over
    /// the other. `WorldRenderer.renderWorld` draws them after everything else.
    pub fn emitHaze(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        eye: Vec3,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const first: usize = io_count.*;
        for (self.particles.items) |p| {
            const puff: Puff = Puff.of(p) orelse continue;
            if (io_count.* >= out_boxes.len) {
                break;
            }
            const middle: Vec = phys_world.worldToLocal(p.world_pos);
            // No two of them lie the same way.
            var box: entities_fx.OrientedBoxInstance = .fromYawPitch(
                .{ middle[0], middle[1], middle[2] },
                @splat(puff.half_m),
                p.size * 300.0 + p.age * 0.5,
                0.15,
                puff.color,
                -1.0,
            );
            box.center_pad[3] = 1.0 - puff.cover;
            out_boxes[io_count.*] = box;
            io_count.* += 1;
        }
        pdq(entities_fx.OrientedBoxInstance, out_boxes[first..io_count.*], eye, isFartherFrom);
    }

    /// Compute continuous ambient soundscape targets (`fire_crackle`, `mountain_wind`, `brook_stream`,
    /// `rain_patter`, `day_birds`, `night_crickets`) from live nearby fire, water, elevation, and weather.
    pub fn computeAmbientMixTargets(
        self: *const BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        clock: BackcountryClock,
    ) wilderness_audio.AmbientMixTargets {
        const player_w: [3]f64 = phys_world.worldPositionF64();
        const shelter: f32 = computeOverheadShelter(world, player_w);
        const open_air: f32 = clamp01(1.0 - shelter * 0.75);

        // 1. Fire crackle intensity from all active FireElements within 18 m.
        var fire_sum: f32 = 0.0;
        for (self.fire_elements) |elem| {
            if (!elem.active or elem.intensity < 0.06) {
                continue;
            }
            const fwp: [3]f64 = self.fireElementWorldPos(phys_world, elem) orelse continue;
            const dx: f32 = @floatCast(player_w[0] - fwp[0]);
            const dy: f32 = @floatCast(player_w[1] - fwp[1]);
            const dz: f32 = @floatCast(player_w[2] - fwp[2]);
            const dist: f32 = sqrt(dx * dx + dy * dy + dz * dz);
            if (dist < 18.0) {
                const lin: f32 = clamp01(1.0 - dist / 18.0);
                fire_sum += elem.intensity * lin * lin;
            }
        }
        const fire_level: f32 = clamp01(sqrt(fire_sum) * 0.68);

        // 2. Brook proximity sampled on a light 5x5x3 stride around the player (<= 75 lookups).
        var water_hits: u32 = 0;
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        for (0..5 * 5 * 3) |which| {
            const place: [3]i32 = voxel.blockAt(.{
                player_w[0] + _f64(which / 15) * 6.0 - 12.0,
                player_w[1] + _f64((which / 3) % 5) * 6.0 - 12.0,
                player_w[2] + _f64(which % 3) * 2.0 - 2.0,
            });
            const blk: voxel.Block = world.getLoadedBlock(place[0], place[1], place[2]) orelse continue;
            if (blk.typ == bb.water) {
                water_hits += 1;
            }
        }
        const brook_level: f32 = clamp01(_f32(water_hits) / 8.0);

        // 3. Ridge wind + alpine rain/snow + calm day birds vs night crickets.
        const elev_boost: f32 = clamp01((_f32(player_w[2]) - 36.0) / 55.0);
        const wind_level: f32 = clamp01((0.18 + self.wind_speed * 0.52 + elev_boost * 0.38) * open_air);
        const rain_level: f32 = clamp01(self.rain_intensity * (0.35 + 0.65 * open_air));
        const calm: f32 = clamp01(1.0 - self.rain_intensity * 1.2 - self.weather.snow_intensity * 1.1);
        const birds_level: f32 = if (!clock.is_night) calm * (0.45 + 0.55 * open_air) else 0.0;
        const crickets_level: f32 = if (clock.is_night) calm * (0.50 + 0.50 * open_air) else 0.0;

        return .{
            .fire_intensity = fire_level,
            .wind_level = wind_level,
            .brook_level = brook_level,
            .rain_level = rain_level,
            .birds_level = birds_level,
            .crickets_level = crickets_level,
        };
    }

    fn appendInt(
        allocator: Allocator,
        out: *ArrayList(u8),
        comptime T: type,
        value: T,
    ) Allocator.Error!void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        writeInt(T, &bytes, value, .little);
        try out.appendSlice(allocator, &bytes);
    }

    fn appendF32(
        allocator: Allocator,
        out: *ArrayList(u8),
        value: f32,
    ) Allocator.Error!void {
        try appendInt(allocator, out, u32, @bitCast(value));
    }

    fn appendF64(
        allocator: Allocator,
        out: *ArrayList(u8),
        value: f64,
    ) Allocator.Error!void {
        try appendInt(allocator, out, u64, @bitCast(value));
    }

    fn readNextInt(
        bytes: []const u8,
        cursor: *usize,
        comptime T: type,
    ) error{InvalidBackcountryArchive}!T {
        if (cursor.* + @sizeOf(T) > bytes.len) {
            return error.InvalidBackcountryArchive;
        }
        const val: T = readInt(T, bytes[cursor.*..][0..@sizeOf(T)], .little);
        cursor.* += @sizeOf(T);
        return val;
    }

    fn readNextF32(bytes: []const u8, cursor: *usize) error{InvalidBackcountryArchive}!f32 {
        const bits: u32 = try readNextInt(bytes, cursor, u32);
        const val: f32 = @bitCast(bits);
        if (val != val) {
            return error.InvalidBackcountryArchive;
        }
        return val;
    }

    fn readNextF64(bytes: []const u8, cursor: *usize) error{InvalidBackcountryArchive}!f64 {
        const bits: u64 = try readNextInt(bytes, cursor, u64);
        const val: f64 = @bitCast(bits);
        if (val != val) {
            return error.InvalidBackcountryArchive;
        }
        return val;
    }

    /// Encode all persistent *Outfirst Trails* state into a self-verifying `OFTB` + CRC32 byte slice
    /// stored inside `.cubyzsave` (`backcountry.bin`).
    pub fn encodeBackcountryBin(self: *const BackcountryState, allocator: Allocator) Allocator.Error![]u8 {
        var out: ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);

        // 12-byte header: magic "OFTB" + version + placeholder CRC32 patched after payload.
        try out.appendSlice(allocator, &backcountry_bin_magic);
        try appendInt(allocator, &out, u32, backcountry_bin_version);
        const crc_offset: usize = out.items.len;
        try appendInt(allocator, &out, u32, 0);

        // World/weather/vitals header.
        try appendF32(allocator, &out, self.sim_time_sec);
        try appendInt(allocator, &out, u8, @backingInt(self.weather.kind));
        try appendInt(allocator, &out, u8, @backingInt(self.weather.target_kind));
        try appendF32(allocator, &out, self.weather.transition_t);
        try appendF32(allocator, &out, self.weather.next_change_sec);
        try appendF32(allocator, &out, self.rain_intensity);
        try appendF32(allocator, &out, self.weather.snow_intensity);
        try appendF32(allocator, &out, self.wind_speed);
        try appendF32(allocator, &out, self.weather.wind_angle_rad);

        try appendF32(allocator, &out, self.vitals.needs.hunger.level);
        try appendF32(allocator, &out, self.vitals.needs.cold.level);
        try appendF32(allocator, &out, 0.0); // How wet the hiker was, until the end of 2026: nothing asks for it.
        try appendInt(allocator, &out, u32, self.vitals.days_survived);
        try appendF64(allocator, &out, self.vitals.distance_hiked_m);
        try appendF64(allocator, &out, self.vitals.last_camp_pos[0]);
        try appendF64(allocator, &out, self.vitals.last_camp_pos[1]);
        try appendF64(allocator, &out, self.vitals.last_camp_pos[2]);

        // 1. Firewood records (bounded by max_dormant_firewood).
        const wood_count: usize = @min(self.firewoods.items.len, max_dormant_firewood);
        try appendInt(allocator, &out, u32, @intCast(wood_count));
        for (self.firewoods.items[0..wood_count]) |w| {
            try appendInt(allocator, &out, u32, w.wood_id);
            try appendInt(allocator, &out, u8, @backingInt(w.size));
            try appendF64(allocator, &out, w.world_pos[0]);
            try appendF64(allocator, &out, w.world_pos[1]);
            try appendF64(allocator, &out, w.world_pos[2]);
            try appendF32(allocator, &out, w.rot[0]);
            try appendF32(allocator, &out, w.rot[1]);
            try appendF32(allocator, &out, w.rot[2]);
            try appendF32(allocator, &out, w.rot[3]);
            try appendF32(allocator, &out, w.fuel_sec);
            try appendF32(allocator, &out, w.max_fuel_sec);
            try appendF32(allocator, &out, w.moisture);
            try appendF32(allocator, &out, w.surface_heat);
            try appendF32(allocator, &out, w.char_ratio);
            try appendInt(allocator, &out, i32, w.scatter_chunk[0]);
            try appendInt(allocator, &out, i32, w.scatter_chunk[1]);
            try appendInt(allocator, &out, u8, w.scatter_bit);
        }

        // 2. Active cellular FireElements.
        var active_fire_count: u32 = 0;
        for (self.fire_elements) |elem| {
            if (elem.active) {
                active_fire_count += 1;
            }
        }
        try appendInt(allocator, &out, u32, active_fire_count);
        for (self.fire_elements) |elem| {
            if (!elem.active) {
                continue;
            }
            try appendInt(allocator, &out, u32, elem.wood_id);
            try appendF32(allocator, &out, elem.local_pos[0]);
            try appendF32(allocator, &out, elem.local_pos[1]);
            try appendF32(allocator, &out, elem.local_pos[2]);
            try appendF32(allocator, &out, elem.intensity);
            try appendF32(allocator, &out, elem.age_sec);
            try appendF32(allocator, &out, elem.phase);
        }

        // 3. Cooking records.
        const cook_count: usize = @min(self.cooking_bodies.items.len, max_cooking_bodies);
        try appendInt(allocator, &out, u32, @intCast(cook_count));
        for (self.cooking_bodies.items[0..cook_count]) |rec| {
            try appendInt(allocator, &out, u8, @backingInt(rec.kind));
            try appendF64(allocator, &out, rec.world_pos[0]);
            try appendF64(allocator, &out, rec.world_pos[1]);
            try appendF64(allocator, &out, rec.world_pos[2]);
            try appendF32(allocator, &out, rec.rot[0]);
            try appendF32(allocator, &out, rec.rot[1]);
            try appendF32(allocator, &out, rec.rot[2]);
            try appendF32(allocator, &out, rec.rot[3]);
            try appendF32(allocator, &out, rec.cook_progress);
        }

        // 4. Tree trail flags.
        const flag_count: usize = @min(self.trail_flags.items.len, max_trail_flags);
        try appendInt(allocator, &out, u32, @intCast(flag_count));
        for (self.trail_flags.items[0..flag_count]) |flag| {
            try appendInt(allocator, &out, u32, flag.id);
            for (flag.trunk.low ++ flag.trunk.high) |bound| {
                try appendInt(allocator, &out, i32, bound);
            }
            try appendInt(allocator, &out, u8, @backingInt(flag.face));
            try appendInt(allocator, &out, u8, @backingInt(flag.color));
            try appendInt(allocator, &out, u16, flag.placed_day);
            try appendInt(allocator, &out, u32, flag.owner_peer_id);
        }

        // 5. Stacked stone cairns.
        const cairn_count: usize = @min(self.stone_cairns.items.len, max_stone_cairns);
        try appendInt(allocator, &out, u32, @intCast(cairn_count));
        for (self.stone_cairns.items[0..cairn_count]) |cairn| {
            try appendInt(allocator, &out, u32, cairn.id);
            try appendInt(allocator, &out, i32, cairn.base_block[0]);
            try appendInt(allocator, &out, i32, cairn.base_block[1]);
            try appendInt(allocator, &out, i32, cairn.base_block[2]);
            try appendInt(allocator, &out, u8, cairn.stone_count);
            try appendInt(allocator, &out, u32, cairn.owner_peer_id);
        }

        // 6. Passive traps (rabbit snares & wicker fish traps).
        const trap_count: usize = @min(self.traps.items.len, max_traps);
        try appendInt(allocator, &out, u32, @intCast(trap_count));
        for (self.traps.items[0..trap_count]) |trap| {
            try appendInt(allocator, &out, u32, trap.id);
            try appendInt(allocator, &out, u8, @backingInt(trap.kind));
            try appendInt(allocator, &out, i32, trap.world_pos[0]);
            try appendInt(allocator, &out, i32, trap.world_pos[1]);
            try appendInt(allocator, &out, i32, trap.world_pos[2]);
            try appendF32(allocator, &out, trap.facing_yaw);
            try appendInt(allocator, &out, u8, @backingInt(trap.state));
            try appendF32(allocator, &out, trap.habitat_score);
            try appendF64(allocator, &out, trap.placed_time_sec);
            try appendF64(allocator, &out, trap.next_eval_time_sec);
            try appendInt(allocator, &out, u32, trap.owner_peer_id);
        }

        // 7. 64x64 m Ecological depletion map.
        const eco_count: usize = @min(self.eco_cells.count(), 4096);
        try appendInt(allocator, &out, u32, @intCast(eco_count));
        var eco_it: std.hash_map.Auto([2]i32, EcoCellState).Iterator = self.eco_cells.iterator();
        var eco_written: usize = 0;
        while (eco_it.next()) |entry| {
            if (eco_written >= eco_count) {
                break;
            }
            try appendInt(allocator, &out, i32, entry.key_ptr.*[0]);
            try appendInt(allocator, &out, i32, entry.key_ptr.*[1]);
            try appendF32(allocator, &out, entry.value_ptr.*.yield_factor);
            try appendF64(allocator, &out, entry.value_ptr.*.last_update_sec);
            eco_written += 1;
        }

        // 8. Gathered scatter depletion bitmasks.
        const scatter_count: usize = @min(self.gathered_scatter.count(), 4096);
        try appendInt(allocator, &out, u32, @intCast(scatter_count));
        var sc_it: std.hash_map.Auto([2]i32, u64).Iterator = self.gathered_scatter.iterator();
        var sc_written: usize = 0;
        while (sc_it.next()) |entry| {
            if (sc_written >= scatter_count) {
                break;
            }
            try appendInt(allocator, &out, i32, entry.key_ptr.*[0]);
            try appendInt(allocator, &out, i32, entry.key_ptr.*[1]);
            try appendInt(allocator, &out, u64, entry.value_ptr.*);
            sc_written += 1;
        }

        const payload_crc: u32 = Crc32.hash(out.items[12..]);
        writeInt(u32, out.items[crc_offset..][0..4], payload_crc, .little);
        return out.toOwnedSlice(allocator);
    }

    /// Verify magic/version/CRC32 and read what `encodeBackcountryBin` wrote: a state whose things have no bodies yet.
    /// Rejects corrupted archives with `error.InvalidBackcountryArchive`.
    fn readBackcountryBin(
        allocator: Allocator,
        world_seed: u64,
        bytes: []const u8,
    ) !BackcountryState {
        if (bytes.len < 12) {
            return error.InvalidBackcountryArchive;
        }
        if (!eql(u8, bytes[0..4], &backcountry_bin_magic)) {
            return error.InvalidBackcountryArchive;
        }
        var cursor: usize = 4;
        const version: u32 = try readNextInt(bytes, &cursor, u32);
        if (version != backcountry_bin_version) {
            return error.InvalidBackcountryArchive;
        }
        const expected_crc: u32 = try readNextInt(bytes, &cursor, u32);
        if (Crc32.hash(bytes[12..]) != expected_crc) {
            return error.InvalidBackcountryArchive;
        }

        var staged: BackcountryState = .init(allocator, world_seed);
        errdefer staged.deinit();

        staged.sim_time_sec = try readNextF32(bytes, &cursor);
        const wk_u8: u8 = try readNextInt(bytes, &cursor, u8);
        const wtk_u8: u8 = try readNextInt(bytes, &cursor, u8);
        staged.weather.kind = std.enums.fromInt(WeatherKind, wk_u8) orelse return error.InvalidBackcountryArchive;
        staged.weather.target_kind = std.enums.fromInt(WeatherKind, wtk_u8) orelse
            return error.InvalidBackcountryArchive;
        staged.weather.transition_t = clamp01(try readNextF32(bytes, &cursor));
        staged.weather.next_change_sec = @max(1.0, try readNextF32(bytes, &cursor));
        staged.rain_intensity = clamp01(try readNextF32(bytes, &cursor));
        staged.weather.snow_intensity = clamp01(try readNextF32(bytes, &cursor));
        staged.wind_speed = clamp(try readNextF32(bytes, &cursor), 0.0, 2.0);
        staged.weather.wind_angle_rad = try readNextF32(bytes, &cursor);
        staged.wind_dir_xy = .{ cosRad(staged.weather.wind_angle_rad), sinRad(staged.weather.wind_angle_rad) };

        staged.vitals.needs.hunger.level = clamp01(try readNextF32(bytes, &cursor));
        staged.vitals.needs.cold.level = clamp01(try readNextF32(bytes, &cursor));
        _ = try readNextF32(bytes, &cursor); // How wet the hiker was.
        staged.vitals.days_survived = try readNextInt(bytes, &cursor, u32);
        staged.vitals.distance_hiked_m = @max(0.0, try readNextF64(bytes, &cursor));
        staged.vitals.last_camp_pos = .{
            try readNextF64(bytes, &cursor),
            try readNextF64(bytes, &cursor),
            try readNextF64(bytes, &cursor),
        };

        const wood_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (wood_count > max_dormant_firewood) {
            return error.InvalidBackcountryArchive;
        }
        var wi: u32 = 0;
        while (wi < wood_count) : (wi += 1) {
            const wid: u32 = try readNextInt(bytes, &cursor, u32);
            const sz_u8: u8 = try readNextInt(bytes, &cursor, u8);
            const size: FirewoodSize = std.enums.fromInt(FirewoodSize, sz_u8) orelse
                return error.InvalidBackcountryArchive;
            const wp: [3]f64 = .{
                try readNextF64(bytes, &cursor),
                try readNextF64(bytes, &cursor),
                try readNextF64(bytes, &cursor),
            };
            const rot: Quat = .{
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
            };
            const fuel_sec: f32 = @max(0.0, try readNextF32(bytes, &cursor));
            const max_fuel: f32 = @max(1.0, try readNextF32(bytes, &cursor));
            const moisture: f32 = clamp01(try readNextF32(bytes, &cursor));
            const surf_heat: f32 = clamp(try readNextF32(bytes, &cursor), 0.0, 3.0);
            const char_ratio: f32 = clamp01(try readNextF32(bytes, &cursor));
            const sc_x: i32 = try readNextInt(bytes, &cursor, i32);
            const sc_y: i32 = try readNextInt(bytes, &cursor, i32);
            const sc_bit: u8 = try readNextInt(bytes, &cursor, u8);
            try staged.firewoods.append(staged.allocator, .{
                .wood_id = wid,
                .phys_entity_id = 0,
                .size = size,
                .world_pos = wp,
                .rot = rot,
                .fuel_sec = fuel_sec,
                .max_fuel_sec = max_fuel,
                .moisture = moisture,
                .surface_heat = surf_heat,
                .char_ratio = char_ratio,
                .dormant = true,
                .scatter_chunk = .{ sc_x, sc_y },
                .scatter_bit = sc_bit,
            });
            staged.next_wood_id = @max(staged.next_wood_id, wid +| 1);
        }

        const fire_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (fire_count > max_fire_elements) {
            return error.InvalidBackcountryArchive;
        }
        var fi: u32 = 0;
        while (fi < fire_count) : (fi += 1) {
            const fwid: u32 = try readNextInt(bytes, &cursor, u32);
            const lpos: [3]f32 = .{
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
            };
            const intensity: f32 = clamp01(try readNextF32(bytes, &cursor));
            const age: f32 = @max(0.0, try readNextF32(bytes, &cursor));
            const phase: f32 = try readNextF32(bytes, &cursor);
            staged.fire_elements[fi] = .{
                .active = true,
                .wood_id = fwid,
                .local_pos = lpos,
                .intensity = intensity,
                .age_sec = age,
                .phase = phase,
                .spread_timer = 2.0,
            };
        }

        const cook_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (cook_count > max_cooking_bodies) {
            return error.InvalidBackcountryArchive;
        }
        var ci: u32 = 0;
        while (ci < cook_count) : (ci += 1) {
            const ck_u8: u8 = try readNextInt(bytes, &cursor, u8);
            const ckind: CookingFoodKind = std.enums.fromInt(CookingFoodKind, ck_u8) orelse
                return error.InvalidBackcountryArchive;
            const cwp: [3]f64 = .{
                try readNextF64(bytes, &cursor),
                try readNextF64(bytes, &cursor),
                try readNextF64(bytes, &cursor),
            };
            const crot: Quat = .{
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
                try readNextF32(bytes, &cursor),
            };
            const prog: f32 = clamp(try readNextF32(bytes, &cursor), 0.0, 2.0);
            try staged.cooking_bodies.append(staged.allocator, .{
                .cook_id = staged.next_cook_id,
                .phys_entity_id = 0,
                .kind = ckind,
                .world_pos = cwp,
                .rot = crot,
                .cook_progress = prog,
            });
            staged.next_cook_id += 1;
        }

        const flag_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (flag_count > max_trail_flags) {
            return error.InvalidBackcountryArchive;
        }
        var fli: u32 = 0;
        while (fli < flag_count) : (fli += 1) {
            const id: u32 = try readNextInt(bytes, &cursor, u32);
            var trunk: voxel.BlockBox = undefined;
            for (&trunk.low) |*bound| {
                bound.* = try readNextInt(bytes, &cursor, i32);
            }
            for (&trunk.high) |*bound| {
                bound.* = try readNextInt(bytes, &cursor, i32);
            }
            const face_u8: u8 = try readNextInt(bytes, &cursor, u8);
            const col_u8: u8 = try readNextInt(bytes, &cursor, u8);
            const face: voxel.Neighbor = std.enums.fromInt(voxel.Neighbor, face_u8) orelse
                return error.InvalidBackcountryArchive;
            const col: FlagColor = std.enums.fromInt(FlagColor, col_u8) orelse
                return error.InvalidBackcountryArchive;
            const day: u16 = try readNextInt(bytes, &cursor, u16);
            const owner: u32 = try readNextInt(bytes, &cursor, u32);
            try staged.trail_flags.append(staged.allocator, .{
                .id = id,
                .trunk = trunk,
                .face = face,
                .color = col,
                .placed_day = day,
                .owner_peer_id = owner,
            });
            staged.next_flag_id = @max(staged.next_flag_id, id + 1);
        }

        const cairn_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (cairn_count > max_stone_cairns) {
            return error.InvalidBackcountryArchive;
        }
        var cai: u32 = 0;
        while (cai < cairn_count) : (cai += 1) {
            const id: u32 = try readNextInt(bytes, &cursor, u32);
            const bb_pos: [3]i32 = .{
                try readNextInt(bytes, &cursor, i32),
                try readNextInt(bytes, &cursor, i32),
                try readNextInt(bytes, &cursor, i32),
            };
            const cnt: u8 = @min(try readNextInt(bytes, &cursor, u8), 5);
            const owner: u32 = try readNextInt(bytes, &cursor, u32);
            try staged.stone_cairns.append(staged.allocator, .{
                .id = id,
                .base_block = bb_pos,
                .stone_count = @max(cnt, 1),
                .owner_peer_id = owner,
            });
            staged.next_cairn_id = @max(staged.next_cairn_id, id + 1);
        }

        const trap_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (trap_count > max_traps) {
            return error.InvalidBackcountryArchive;
        }
        var ti: u32 = 0;
        while (ti < trap_count) : (ti += 1) {
            const id: u32 = try readNextInt(bytes, &cursor, u32);
            const tk_u8: u8 = try readNextInt(bytes, &cursor, u8);
            const tkind: TrapKind = std.enums.fromInt(TrapKind, tk_u8) orelse
                return error.InvalidBackcountryArchive;
            const tpos: [3]i32 = .{
                try readNextInt(bytes, &cursor, i32),
                try readNextInt(bytes, &cursor, i32),
                try readNextInt(bytes, &cursor, i32),
            };
            const yaw: f32 = try readNextF32(bytes, &cursor);
            const st_u8: u8 = try readNextInt(bytes, &cursor, u8);
            const tstate: TrapState = std.enums.fromInt(TrapState, st_u8) orelse
                return error.InvalidBackcountryArchive;
            const hab: f32 = clamp01(try readNextF32(bytes, &cursor));
            const placed_t: f64 = try readNextF64(bytes, &cursor);
            const next_t: f64 = try readNextF64(bytes, &cursor);
            const owner: u32 = try readNextInt(bytes, &cursor, u32);
            try staged.traps.append(staged.allocator, .{
                .id = id,
                .kind = tkind,
                .world_pos = tpos,
                .facing_yaw = yaw,
                .state = tstate,
                .habitat_score = hab,
                .placed_time_sec = placed_t,
                .next_eval_time_sec = next_t,
                .owner_peer_id = owner,
            });
            staged.next_trap_id = @max(staged.next_trap_id, id + 1);
        }

        const eco_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (eco_count > 4096) {
            return error.InvalidBackcountryArchive;
        }
        var ei: u32 = 0;
        while (ei < eco_count) : (ei += 1) {
            const ex: i32 = try readNextInt(bytes, &cursor, i32);
            const ey: i32 = try readNextInt(bytes, &cursor, i32);
            const yld: f32 = clamp(try readNextF32(bytes, &cursor), 0.15, 1.0);
            const upd: f64 = try readNextF64(bytes, &cursor);
            try staged.eco_cells.put(staged.allocator, .{ ex, ey }, .{
                .yield_factor = yld,
                .last_update_sec = upd,
            });
        }

        const scatter_count: u32 = try readNextInt(bytes, &cursor, u32);
        if (scatter_count > 4096) {
            return error.InvalidBackcountryArchive;
        }
        var sci: u32 = 0;
        while (sci < scatter_count) : (sci += 1) {
            const sx: i32 = try readNextInt(bytes, &cursor, i32);
            const sy: i32 = try readNextInt(bytes, &cursor, i32);
            const mask: u64 = try readNextInt(bytes, &cursor, u64);
            try staged.gathered_scatter.put(staged.allocator, .{ sx, sy }, mask);
        }
        return staged;
    }

    /// Restore persisted *Outfirst Trails* state from a save, rehydrating nearby firewood and cooking rigid bodies into
    /// `phys_world`, which holds none of them yet. A corrupted archive leaves `self` untouched.
    pub fn decodeBackcountryBin(
        self: *BackcountryState,
        bytes: []const u8,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
    ) !void {
        const saved: BackcountryState = try readBackcountryBin(self.allocator, self.world_seed, bytes);
        self.deinit();
        self.* = saved;
        // The saved world of a friend holds numbers that the guests of this game may be given again.
        self.numberThingsFrom(1);
        self.syncFirewoodStasis(phys_world, item_registry, true);
        for (self.cooking_bodies.items) |*food| {
            spawnFoodBody(phys_world, item_registry, food);
        }
    }

    /// What a host tells its guests of its camp, for `followHost`: the number of each piece of food and whether it lies
    /// still, whether each piece of wood does, then all that a save holds.
    pub fn encodeCamp(
        self: *const BackcountryState,
        allocator: Allocator,
        phys_world: *const physics.VoxelPhysicsWorld,
    ) Allocator.Error![]u8 {
        const saved: []u8 = try self.encodeBackcountryBin(allocator);
        defer allocator.free(saved);
        var out: ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        const food_count: usize = @min(self.cooking_bodies.items.len, max_cooking_bodies);
        try appendInt(allocator, &out, u16, @intCast(food_count));
        for (self.cooking_bodies.items[0..food_count]) |food| {
            try appendInt(allocator, &out, u32, food.cook_id);
            try appendInt(allocator, &out, u8, @intFromBool(phys_world.liesStill(food.phys_entity_id)));
        }
        const wood_count: usize = @min(self.firewoods.items.len, max_dormant_firewood);
        try appendInt(allocator, &out, u16, @intCast(wood_count));
        for (self.firewoods.items[0..wood_count]) |wood| {
            try appendInt(allocator, &out, u8, @intFromBool(phys_world.liesStill(wood.phys_entity_id)));
        }
        try out.appendSlice(allocator, saved);
        return out.toOwnedSlice(allocator);
    }

    /// Takes over what the host tells of its camp (`encodeCamp`): the wood with its fires, the food, the flags, cairns
    /// and traps, and the weather. What is in both games keeps its body here. The player's own stays as it is: hunger
    /// and cold, what their hands are at, their compass, the smoke in the air.
    pub fn followHost(
        self: *BackcountryState,
        camp: []const u8,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
    ) !void {
        var cursor: usize = 0;
        const food_count: usize = try readNextInt(camp, &cursor, u16);
        if (food_count > max_cooking_bodies) {
            return error.InvalidBackcountryArchive;
        }
        var food_ids: [max_cooking_bodies]u32 = @splat(0);
        var is_food_still: [max_cooking_bodies]bool = @splat(false);
        for (food_ids[0..food_count], is_food_still[0..food_count]) |*cook_id, *is_still| {
            cook_id.* = try readNextInt(camp, &cursor, u32);
            is_still.* = try readNextInt(camp, &cursor, u8) != 0;
        }
        const wood_count: usize = try readNextInt(camp, &cursor, u16);
        if (wood_count > max_dormant_firewood) {
            return error.InvalidBackcountryArchive;
        }
        var is_wood_still: [max_dormant_firewood]bool = @splat(false);
        for (is_wood_still[0..wood_count]) |*is_still| {
            is_still.* = try readNextInt(camp, &cursor, u8) != 0;
        }
        var host: BackcountryState = try readBackcountryBin(self.allocator, self.world_seed, camp[cursor..]);
        defer host.deinit();
        if (host.cooking_bodies.items.len != food_count or host.firewoods.items.len != wood_count) {
            return error.InvalidBackcountryArchive;
        }
        for (host.cooking_bodies.items, food_ids[0..food_count]) |*food, cook_id| {
            food.cook_id = cook_id;
        }

        try self.followWood(&host, is_wood_still[0..wood_count], phys_world);
        self.followFood(&host, is_food_still[0..food_count], phys_world, item_registry);
        self.fire_elements = host.fire_elements;
        swap(ArrayList(TrailFlag), &self.trail_flags, &host.trail_flags);
        swap(ArrayList(StoneCairn), &self.stone_cairns, &host.stone_cairns);
        swap(ArrayList(TrapEntry), &self.traps, &host.traps);
        swap(std.hash_map.Auto([2]i32, EcoCellState), &self.eco_cells, &host.eco_cells);
        swap(std.hash_map.Auto([2]i32, u64), &self.gathered_scatter, &host.gathered_scatter);
        const cur_precip: f32 = host.weather.kind.precipTarget();
        const nxt_precip: f32 = host.weather.target_kind.precipTarget();
        const precip: f32 = mixF32(cur_precip, nxt_precip, host.weather.transition_t);
        const guest_is_alpine: bool = phys_world.worldPositionF64()[2] > 62.0;
        const guest_snow_mode: bool = guest_is_alpine or
            host.weather.kind == .alpine_snow or
            (host.weather.target_kind == .alpine_snow and host.weather.transition_t > 0.5);
        self.weather = host.weather;
        self.rain_intensity = if (guest_snow_mode) 0.0 else precip;
        self.weather.snow_intensity = if (guest_snow_mode) precip else 0.0;
        self.wind_dir_xy = host.wind_dir_xy;
        self.wind_speed = host.wind_speed;
        self.syncFirewoodStasis(phys_world, item_registry, true);
    }

    /// How far a thing may lie from where it lies still at the host, in meters, before it is put there.
    const most_apart_m: f32 = 0.25;

    /// Puts the host's list of wood in the place of the one here, and gives each piece the body that it has here. Where
    /// a piece is the host knows better only if it lies still there: far from its own player the host has no land, and
    /// what a guest drops there hangs in the air. Strewn wood where the host has not been stays too.
    fn followWood(
        self: *BackcountryState,
        host: *BackcountryState,
        is_still_there: []const bool,
        phys_world: *physics.VoxelPhysicsWorld,
    ) !void {
        try host.firewoods.ensureUnusedCapacity(self.allocator, self.firewoods.items.len);
        for (host.firewoods.items, is_still_there) |*theirs, is_still| {
            const index: usize = self.findSameWood(theirs.*) orelse continue;
            const mine: FirewoodRecord = self.firewoods.swapRemove(index);
            if (self.bow_drill_target_wood_id == mine.wood_id) {
                self.bow_drill_target_wood_id = theirs.wood_id;
            }
            theirs.phys_entity_id = mine.phys_entity_id;
            theirs.dormant = mine.dormant;
            theirs.shelter_factor = mine.shelter_factor;
            theirs.shelter_timer = mine.shelter_timer;
            theirs.needs_settle_report = mine.needs_settle_report;
            if (is_still and !mine.needs_settle_report) {
                phys_world.putBodyAt(mine.phys_entity_id, theirs.world_pos, theirs.rot, most_apart_m);
            } else {
                theirs.world_pos = mine.world_pos;
                theirs.rot = mine.rot;
            }
        }
        for (self.firewoods.items) |mine| {
            if (mine.scatter_bit < 64 and !host.isGathered(mine)) {
                host.firewoods.appendAssumeCapacity(mine);
                continue;
            }
            // It was taken there, or it has burned down.
            if (mine.fuel_sec < 2.0) {
                self.emitSparkBurst(mine.world_pos, 18, 1.35);
                self.burnout_events_total += 1;
            }
            removeWoodBody(phys_world, mine);
        }
        swap(ArrayList(FirewoodRecord), &self.firewoods, &host.firewoods);
    }

    /// The same for the food.
    fn followFood(
        self: *BackcountryState,
        host: *BackcountryState,
        is_still_there: []const bool,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
    ) void {
        for (host.cooking_bodies.items, is_still_there) |*theirs, is_still| {
            const index: usize = self.findFoodIndexById(theirs.cook_id) orelse {
                spawnFoodBody(phys_world, item_registry, theirs);
                continue;
            };
            const mine: CookingRecord = self.cooking_bodies.swapRemove(index);
            theirs.phys_entity_id = mine.phys_entity_id;
            theirs.steam_timer = mine.steam_timer;
            theirs.needs_settle_report = mine.needs_settle_report;
            if (is_still and !mine.needs_settle_report) {
                phys_world.putBodyAt(mine.phys_entity_id, theirs.world_pos, theirs.rot, most_apart_m);
            } else {
                theirs.world_pos = mine.world_pos;
                theirs.rot = mine.rot;
            }
        }
        for (self.cooking_bodies.items) |mine| {
            _ = phys_world.removeDynamicBodyById(mine.phys_entity_id);
        }
        swap(ArrayList(CookingRecord), &self.cooking_bodies, &host.cooking_bodies);
    }
};

// ============================================================================
// Milestone B2 Verification Tests
// ============================================================================

/// A stone floor whose top is at 11 m, from 2 to 14 m along x and along y, with open air over it.
fn buildFlatStoneTestWorld(
    allocator: Allocator,
    block_reg: *voxel.BlockRegistry,
    item_reg: *items.ItemRegistry,
    world: *world_sim.ServerWorld,
    vfs: *world_sim.VirtualFs,
) !void {
    try block_reg.registerBuiltInBlocks();
    try item_reg.registerBuiltInItems(block_reg);
    world.* = world_sim.ServerWorld.init(allocator, 1337, block_reg, item_reg);
    vfs.* = world_sim.VirtualFs.initMemory(allocator);
    const stone: voxel.Block = .{ .typ = block_reg.built_ins.stone, .data = 0 };
    try world.setBlocks(vfs, .{ .low = .{ 6, 6, 30 }, .high = .{ 41, 41, 32 } }, stone);
    try world.setBlocks(vfs, .{ .low = .{ 6, 6, 33 }, .high = .{ 41, 41, 95 } }, .air);
}

test "B2.1 thin firewood twig settles stably with zero ground tunneling over 300 physics steps" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    const wood_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .twig,
        .{ 8.0, 8.0, 11.45 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    try expect(wood_id != 0);

    var step_i: usize = 0;
    while (step_i < 300) : (step_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const wood: *const FirewoodRecord = bc.findWoodByIdConst(wood_id).?;
    const pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(wood.phys_entity_id).?;
    // Stone top sits at z = 11.0; twig collider half-height is 0.046 -> resting COM z >= 11.015.
    try expect(pose.world_pos[2] >= 11.015 and pose.world_pos[2] <= 11.20);
}

test "B2.2 exact body-local match ignition catches dry twig and fizzles on wet thick log" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    // Rotated 90 deg around Z so local +X points along world +Y!
    const rot90: Quat = quatFromAxisAngle(vec(0.0, 0.0, 1.0), pi * 0.5);
    const twig_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .twig,
        .{ 8.0, 8.0, 11.06 },
        rot90,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    const twig: *const FirewoodRecord = bc.findWoodByIdConst(twig_id).?;
    const twig_pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(twig.phys_entity_id).?;

    // Strike 0.16 m along world +Y from center -> must map to local_pos.x ~= +0.16 m!
    const twig_hit: physics.EntityRayHit = .{
        .entity_id = twig.phys_entity_id,
        .body_index = twig_pose.body_index,
        .kind = .firewood_twig,
        .point_local = twig_pose.local_pos + vec(0.0, 0.16, 0.02),
        .normal = vec(0.0, 0.0, 1.0),
        .distance = 1.2,
    };
    const res_twig: MatchIgniteResult = bc.igniteWoodAtWorldHit(&phys_world, twig_hit, 0.34, 0.45);
    try expectEqual(MatchIgniteResult.ignited, res_twig);
    try expect(bc.fire_elements[0].active);
    try expect(@abs(bc.fire_elements[0].local_pos[0] - 0.16) < 0.02);

    // Wet thick log resists a single match strike -> fizzles with steam.
    const log_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .log,
        .{ 10.0, 8.0, 11.10 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.80,
        .{ 0, 0 },
        255,
    );
    const log_rec: *const FirewoodRecord = bc.findWoodByIdConst(log_id).?;
    const log_pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(log_rec.phys_entity_id).?;
    const log_hit: physics.EntityRayHit = .{
        .entity_id = log_rec.phys_entity_id,
        .body_index = log_pose.body_index,
        .kind = .firewood_log,
        .point_local = log_pose.local_pos,
        .normal = vec(0.0, 0.0, 1.0),
        .distance = 1.5,
    };
    const res_log: MatchIgniteResult = bc.igniteWoodAtWorldHit(&phys_world, log_hit, 0.32, 0.45);
    try expectEqual(MatchIgniteResult.fizzled_wet_or_thick, res_log);
}

test "B2.3 upward convective spread ignites an upper thick log resting above burning kindling" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    const twig_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .twig,
        .{ 8.0, 8.0, 11.05 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    const upper_log_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .log,
        .{ 8.0, 8.0, 11.24 },
        quatFromAxisAngle(vec(0.0, 0.0, 1.0), pi * 0.5),
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );

    // Seed three hot elements along the kindling bed directly beneath the upper log.
    _ = bc.trySeedFireElement(twig_id, .{ -0.14, 0.0, 0.02 }, 0.85, 0.05);
    _ = bc.trySeedFireElement(twig_id, .{ 0.0, 0.0, 0.02 }, 0.90, 0.05);
    _ = bc.trySeedFireElement(twig_id, .{ 0.14, 0.0, 0.02 }, 0.85, 0.05);

    var tick: usize = 0;
    while (tick < 25) : (tick += 1) {
        bc.stepFireElements(&world, &phys_world, 0.20);
    }

    var upper_has_fire: bool = false;
    for (bc.fire_elements) |elem| {
        if (elem.active and elem.wood_id == upper_log_id) {
            upper_has_fire = true;
            break;
        }
    }
    try expect(upper_has_fire);
}

test "B2.4 lower firewood burnout wakes sleeping upper log so it physically collapses onto the hearth" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    // Stack two thick base logs side-by-side and balance an upper log across them.
    const base_a: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .log,
        .{ 8.0, 7.82, 11.09 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    const base_b: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .log,
        .{ 8.0, 8.18, 11.09 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    const upper_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .log,
        .{ 8.0, 8.0, 11.28 },
        quatFromAxisAngle(vec(0.0, 0.0, 1.0), pi * 0.5),
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );

    // Let the pile settle thoroughly into sleep.
    var settle_i: usize = 0;
    while (settle_i < 180) : (settle_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const upper_phys_id: u32 = bc.findWoodByIdConst(upper_id).?.phys_entity_id;
    const pre_pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(upper_phys_id).?;
    // Force upper log asleep to guarantee our wake-before-remove pass is genuinely exercised!
    phys_world.phys_world.bodies.data[pre_pose.body_index].asleep = true;

    // Burn both lower logs out completely.
    bc.findWoodById(base_a).?.fuel_sec = 0.0;
    bc.findWoodById(base_b).?.fuel_sec = 0.0;
    bc.stepFireElements(&world, &phys_world, 0.20);
    try expectEqual(@as(u64, 2), bc.burnout_events_total);

    // Step physics and verify the upper log woke up and dropped cleanly onto the stone floor.
    var fall_i: usize = 0;
    while (fall_i < 90) : (fall_i += 1) {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    const post_pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(upper_phys_id).?;
    try expect(post_pose.world_pos[2] < pre_pose.world_pos[2] - 0.08);
}

test "B2.5 floating-origin 256 m rebase preserves live FireElement world coordinates" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 8.0, 8.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    const wood_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .branch,
        .{ 8.5, 8.2, 11.10 },
        quatFromAxisAngle(vec(0.0, 0.0, 1.0), 0.7),
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    _ = bc.trySeedFireElement(wood_id, .{ 0.22, -0.02, 0.03 }, 0.80, 0.05);
    const before_pos: [3]f64 = bc.fireElementWorldPos(&phys_world, bc.fire_elements[0]).?;

    // Move player past floating_origin_threshold (> 256 m) and trigger a 256 m chunk-aligned rebase!
    phys_world.player.position = vec(260.0, 0.0, 13.0);
    const rebased: bool = phys_world.maybeRebaseOrigin();
    try expect(rebased);
    try expect(phys_world.floating_origin[0] == 256);

    const after_pos: [3]f64 = bc.fireElementWorldPos(&phys_world, bc.fire_elements[0]).?;
    try expect(@abs(after_pos[0] - before_pos[0]) < 0.005);
    try expect(@abs(after_pos[1] - before_pos[1]) < 0.005);
    try expect(@abs(after_pos[2] - before_pos[2]) < 0.005);
}

test "in ten days without food and fire two lines come, each when the plan says, and nothing else changes" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    const stand_m: [3]f64 = .{ 4.0, 4.0, 11.0 + entities_fx.player_middle_m };
    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, stand_m);
    defer phys_world.deinit();

    var hiker: BackcountryState = .init(testing_allocator, 1337);
    defer hiker.deinit();
    // At the same place, and never in need of anything.
    var content: BackcountryState = .init(testing_allocator, 1337);
    defer content.deinit();

    // Ten frames a second for 200 minutes: a day has 20 of them, and its night begins with the 15th.
    const frame_s: f32 = 0.1;
    var hunger: needs.Seen = .{};
    var cold: needs.Seen = .{};
    for (1..200 * 60 * 10) |frame| {
        const now_s: f32 = _f32(frame) * frame_s;
        const clock: BackcountryClock = evaluateBackcountryClock(2 * frame);
        hiker.stepVitals(&world, &phys_world, clock, stand_m, false, frame_s);
        content.stepVitals(&world, &phys_world, clock, stand_m, false, frame_s);
        content.vitals.needs = .{};
        hunger.look(&hiker.vitals.needs.hunger, now_s, frame_s);
        cold.look(&hiker.vitals.needs.cold, now_s, frame_s);
    }
    try hunger.expectAt(&.{ 40, 60, 80, 100, 120, 140, 160, 180 });
    try cold.expectAt(&.{ 16, 36, 56, 76, 96, 116, 136, 156, 176, 196 });
    try expectEqual(9, hiker.vitals.days_survived);

    // The hiker breathes, sees the fire's light and stands as one who had all they needed.
    try expectEqual(content.particles.items.len, hiker.particles.items.len);
    hiker.vitals.needs = content.vitals.needs;
    try expectEqualDeep(content.vitals, hiker.vitals);
}

/// Whether a hiker who stands at `at_m` for 70 seconds is told that they are cold.
fn getsCold(
    world: *const world_sim.ServerWorld,
    phys_world: *const physics.VoxelPhysicsWorld,
    at_m: [3]f64,
    is_night: bool,
    snowfall: f32,
) bool {
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();
    bc.weather.snow_intensity = snowfall;
    const clock: BackcountryClock = evaluateBackcountryClock(if (is_night) 20000 else 6000);
    for (0..700) |_| {
        bc.stepVitals(world, phys_world, clock, at_m, false, 0.1);
        if (bc.vitals.needs.cold.isShown()) {
            return true;
        }
    }
    return false;
}

test "one is cold at night, under leaves too, and in the snow that reaches one, but not under a roof" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    const stand_m: f64 = 11.0 + entities_fx.player_middle_m;
    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, stand_m });
    defer phys_world.deinit();

    // Under the open sky, a roof and the crown of a tree.
    const open_m: [3]f64 = .{ 3.0, 4.0, stand_m };
    const roofed_m: [3]f64 = .{ 6.17, 4.0, stand_m };
    const crown_m: [3]f64 = .{ 9.17, 4.0, stand_m };
    const stone: voxel.Block = .{ .typ = block_reg.built_ins.stone, .data = 0 };
    const leaves: voxel.Block = .{ .typ = block_reg.built_ins.oak_leaves, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 15, 9, 42 }, .high = .{ 21, 15, 42 } }, stone);
    try world.setBlocks(&vfs, .{ .low = .{ 24, 9, 42 }, .high = .{ 30, 15, 42 } }, leaves);
    for ([_][3]f64{ open_m, crown_m }) |at_m| {
        try expect(getsCold(&world, &phys_world, at_m, true, 0.0));
        try expect(!getsCold(&world, &phys_world, at_m, false, 0.0));
    }
    // By day in falling snow. Under the leaves one sees no flake, and would not know why one is cold.
    try expect(getsCold(&world, &phys_world, open_m, false, 0.72));
    try expect(!getsCold(&world, &phys_world, crown_m, false, 0.72));
    try expect(!getsCold(&world, &phys_world, roofed_m, true, 0.0));
    try expect(!getsCold(&world, &phys_world, roofed_m, false, 0.72));

    // By day on snow that lies there, and at the top of a jump over it. Not beside it, nor on a rock that lies in it.
    const snow: voxel.Block = .{ .typ = block_reg.built_ins.snow, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 6, 24, 32 }, .high = .{ 20, 30, 32 } }, snow);
    try world.setBlocks(&vfs, .{ .low = .{ 15, 27, 33 }, .high = .{ 15, 27, 33 } }, stone);
    try expect(getsCold(&world, &phys_world, .{ 3.17, 9.17, stand_m }, false, 0.0));
    try expect(getsCold(&world, &phys_world, .{ 3.17, 9.17, stand_m + 1.92 }, false, 0.0));
    try expect(!getsCold(&world, &phys_world, .{ 3.17, 7.17, stand_m }, false, 0.0));
    try expect(!getsCold(&world, &phys_world, .{ 5.17, 9.17, stand_m + 0.33 }, false, 0.0));
}

test "a fire takes the cold away over a step in the ground, and not through a wall" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 12.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    const night_clock: BackcountryClock = evaluateBackcountryClock(20000);
    try expect(night_clock.is_night);
    try expectEqual(false, evaluateBackcountryClock(17999).is_night);

    // The line has just come.
    const cold: *const needs.Need = &bc.vitals.needs.cold;
    for (0..61) |_| {
        bc.stepVitals(&world, &phys_world, night_clock, .{ 4.0, 4.0, 12.0 }, false, 1.0);
    }
    try expect(cold.isShown());

    // A fire a meter and a half away: the line goes with the first look at it, and after five seconds so has the cold.
    const twig_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .twig,
        .{ 5.5, 4.0, 11.1 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    _ = bc.trySeedFireElement(twig_id, .{ 0.0, 0.0, 0.0 }, 1.0, 0.05);
    _ = bc.trySeedFireElement(twig_id, .{ 0.14, 0.0, 0.0 }, 1.0, 0.05);
    bc.stepVitals(&world, &phys_world, night_clock, .{ 4.0, 4.0, 12.0 }, false, 0.25);
    try expect(!cold.isShown());
    for (0..5) |_| {
        bc.stepVitals(&world, &phys_world, night_clock, .{ 4.0, 4.0, 12.0 }, false, 1.0);
    }
    try expectEqual(0.0, cold.level);
    try expect(bc.vitals.fire_warmth > 0.5);

    // A step one block high between the fire (x=5.5) and player (x=3.8) keeps no warmth off, but a wall does, and be it
    // as thin as one block.
    const stone: voxel.Block = .{ .typ = block_reg.built_ins.stone, .data = 0 };
    const chest_m: [3]f64 = .{ 3.8, 4.0, 12.4 };
    const open_warmth: f32 = bc.computeFireWarmthAt(&world, &phys_world, chest_m);
    try expect(open_warmth > 0.5);
    try world.setBlocks(&vfs, .{ .low = .{ 14, 9, 33 }, .high = .{ 14, 14, 33 } }, stone);
    try expectEqual(open_warmth, bc.computeFireWarmthAt(&world, &phys_world, chest_m));
    try world.setBlocks(&vfs, .{ .low = .{ 14, 9, 34 }, .high = .{ 14, 14, 38 } }, stone);
    const blocked_warmth: f32 = bc.computeFireWarmthAt(&world, &phys_world, chest_m);
    try expect(blocked_warmth < 0.01);
}

test "in creative mode nobody needs anything, and a line that stands there goes" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    const stand_m: [3]f64 = .{ 4.0, 4.0, 11.0 + entities_fx.player_middle_m };
    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, stand_m);
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    const night_clock: BackcountryClock = evaluateBackcountryClock(20000);
    bc.vitals.needs.hunger.level = 1.0;
    bc.vitals.needs.cold.level = 1.0;
    bc.stepVitals(&world, &phys_world, night_clock, stand_m, false, 0.25);
    try expect(bc.vitals.needs.hunger.isShown() and bc.vitals.needs.cold.isShown());
    bc.stepVitals(&world, &phys_world, night_clock, stand_m, true, 0.25);
    try expect(!bc.vitals.needs.hunger.isShown() and !bc.vitals.needs.cold.isShown());

    // Neither grows in ten minutes of night.
    bc.vitals.needs = .{};
    for (0..10 * 60) |_| {
        bc.stepVitals(&world, &phys_world, night_clock, stand_m, true, 1.0);
    }
    try expectEqualDeep(@as(needs.Needs, .{}), bc.vitals.needs);

    // A fire a meter and a half away glows as in any other mode, and goes dark with its last flame.
    const twig_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .twig,
        .{ 5.5, 4.0, 11.1 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    try expect(bc.trySeedFireElement(twig_id, .{ 0.0, 0.0, 0.0 }, 1.0, 0.05));
    for (0..20) |_| {
        bc.stepVitals(&world, &phys_world, night_clock, stand_m, true, 0.25);
    }
    try expect(bc.vitals.fire_warmth > 0.2);
    for (&bc.fire_elements) |*flame| {
        flame.active = false;
    }
    for (0..20) |_| {
        bc.stepVitals(&world, &phys_world, night_clock, stand_m, true, 0.25);
    }
    try expect(bc.vitals.fire_warmth < 0.01);
}

test "B2.7 trail flags, 5-stone cairns, and spring-damped Brass Compass North convergence" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    // Place two spruce trunks, one round and three blocks wide, one a single block, corner to corner, and a fence post
    // beside the first.
    const spruce: voxel.Block = .{ .typ = block_reg.built_ins.spruce_log, .data = 0 };
    const post: voxel.Block = .{ .typ = block_reg.built_ins.oak_fence, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 19, 18, 33 }, .high = .{ 19, 20, 38 } }, spruce);
    try world.setBlocks(&vfs, .{ .low = .{ 18, 19, 33 }, .high = .{ 20, 19, 38 } }, spruce);
    try world.setBlocks(&vfs, .{ .low = .{ 21, 20, 33 }, .high = .{ 21, 20, 38 } }, spruce);
    try world.setBlocks(&vfs, .{ .low = .{ 19, 21, 33 }, .high = .{ 19, 21, 38 } }, post);
    // Tie an orange trail flag onto the first one's +X face: it goes around the whole trunk, and only that one.
    try expectEqual(PlaceFlagOutcome.placed, bc.placeTrailFlag(&world, .{ 20, 19, 34 }, .{ 1, 0, 0 }, 0));
    try expectEqual(@as(usize, 1), bc.trail_flags.items.len);
    try expectEqual(.{ 18, 18, 34 }, bc.trail_flags.items[0].trunk.low);
    try expectEqual(.{ 20, 20, 34 }, bc.trail_flags.items[0].trunk.high);
    // Another on the same side within a meter of its height is the same flag, in the color now chosen.
    bc.active_flag_color = .blue;
    try expectEqual(PlaceFlagOutcome.recolored, bc.placeTrailFlag(&world, .{ 20, 19, 36 }, .{ 1, 0, 0 }, 0));
    try expectEqual(FlagColor.blue, bc.trail_flags.items[0].color);
    // Farther up, on another side, on the other trunk, and on the post there is room for one each.
    try expectEqual(PlaceFlagOutcome.placed, bc.placeTrailFlag(&world, .{ 20, 19, 37 }, .{ 1, 0, 0 }, 0));
    try expectEqual(PlaceFlagOutcome.placed, bc.placeTrailFlag(&world, .{ 19, 18, 34 }, .{ 0, -1, 0 }, 0));
    try expectEqual(PlaceFlagOutcome.placed, bc.placeTrailFlag(&world, .{ 21, 20, 34 }, .{ 1, 0, 0 }, 0));
    try expectEqual(PlaceFlagOutcome.placed, bc.placeTrailFlag(&world, .{ 19, 21, 34 }, .{ 0, 1, 0 }, 0));
    try expectEqual(.{ 21, 20, 34 }, bc.trail_flags.items[3].trunk.low);
    try expectEqual(.{ 21, 20, 34 }, bc.trail_flags.items[3].trunk.high);
    try expectEqual(.{ 19, 21, 34 }, bc.trail_flags.items[4].trunk.low);
    try expectEqual(.{ 19, 21, 34 }, bc.trail_flags.items[4].trunk.high);
    // Breaking the trunk removes the flags attached there automatically.
    try expectEqual(@as(u16, 0), bc.removeFlagsIn(.{ .low = .{ 18, 18, 38 }, .high = .{ 20, 20, 40 } }));
    try expectEqual(@as(u16, 1), bc.removeFlagsIn(.{ .low = .{ 18, 18, 35 }, .high = .{ 20, 20, 37 } }));
    try expectEqual(@as(u16, 2), bc.removeFlagsIn(.{ .low = .{ 17, 17, 32 }, .high = .{ 19, 19, 34 } }));
    try expectEqual(@as(usize, 2), bc.trail_flags.items.len);

    // Stack a 5-stone ridge cairn on stone block (25, 25, 32), capping cleanly at 5. A stone laid down beside it goes
    // on top as well, but not one laid down a meter away.
    for (0..4) |_| {
        try expect(bc.placeOrStackCairn(&world, .{ 25, 25, 32 }));
    }
    try expect(bc.placeOrStackCairn(&world, .{ 26, 24, 32 }));
    try expect(!bc.placeOrStackCairn(&world, .{ 25, 25, 32 }));
    try expectEqual(@as(usize, 1), bc.stone_cairns.items.len);
    try expectEqual(@as(u8, 5), bc.stone_cairns.items[0].stone_count);
    try expect(bc.placeOrStackCairn(&world, .{ 28, 25, 32 }));
    try expectEqual(@as(usize, 2), bc.stone_cairns.items.len);

    // Brass compass spring converges cleanly to target yaw = pi/2 (East -> North is left).
    var compass: CompassNeedleState = .{};
    var i: usize = 0;
    while (i < 120) : (i += 1) {
        compass.step(pi * 0.5, 1.0 / 60.0);
    }
    try expect(@abs(compass.needle_yaw - pi * 0.5) < 0.02);
}

test "B3.1 campfire light clustering merges close flames, ranks nearest first, and caps at 8" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();

    // Two sticks stacked inside one campfire near camera (5, 4, 11.2) -> merge into ONE light bucket!
    const near_a: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .branch,
        .{ 5.0, 4.0, 11.2 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    const near_b: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .log,
        .{ 5.4, 4.2, 11.3 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.0,
        .{ 0, 0 },
        255,
    );
    try expect(bc.trySeedFireElement(near_a, .{ 0.0, 0.0, 0.0 }, 0.85, 0.05));
    try expect(bc.trySeedFireElement(near_b, .{ 0.0, 0.0, 0.0 }, 0.90, 0.05));

    // Spawn 9 separate distant campfires spaced 4 m apart -> total 10 distinct buckets -> capped at 8!
    var camp_i: usize = 0;
    while (camp_i < 9) : (camp_i += 1) {
        const fx: f64 = 12.0 + _f64(camp_i) * 4.0;
        const wid: u32 = try bc.spawnFirewood(
            &phys_world,
            &item_reg,
            .twig,
            .{ fx, 10.0, 11.2 },
            physics.quat_identity,
            .{ 0.0, 0.0, 0.0 },
            0.0,
            .{ 0, 0 },
            255,
        );
        try expect(bc.trySeedFireElement(wid, .{ 0.0, 0.0, 0.0 }, 0.65, 0.05));
    }

    var lights: [max_clustered_fire_lights]ClusteredFireLight = @splat(.{});
    const count: usize = bc.clusterFireLights(&phys_world, .{ 4.0, 4.0, 12.0 }, &lights);
    try expectEqual(@as(usize, 8), count);
    // Light #0 (the primary shadow-casting fire) must be the merged camp nearest to camera (~x=5.2).
    try expect(lights[0].local_pos[0] > 4.5 and lights[0].local_pos[0] < 6.0);
    // Merged two-stick fire has a wider glow radius than a single small twig.
    try expect(lights[0].radius_m > 9.0);
    try expect(lights[0].intensity > lights[7].intensity);
}

test "B4.1 lazy unloaded-chunk trap evaluation, nomadic depletion, and multi-day valley recovery" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    // Plant a 5x5 m grassy woodland clearing + a thick and a thin spruce trunk + a square meter of berry bush for a
    // high rabbit habitat score.
    const grass: voxel.Block = .{ .typ = block_reg.built_ins.grass, .data = 0 };
    const spruce: voxel.Block = .{ .typ = block_reg.built_ins.spruce_log, .data = 0 };
    const bush: voxel.Block = .{ .typ = block_reg.built_ins.berry_bush, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 12, 12, 32 }, .high = .{ 26, 26, 32 } }, grass);
    try world.setBlocks(&vfs, .{ .low = .{ 22, 18, 33 }, .high = .{ 23, 19, 38 } }, spruce);
    try world.setBlocks(&vfs, .{ .low = .{ 19, 24, 33 }, .high = .{ 19, 24, 38 } }, spruce);
    try world.setBlocks(&vfs, .{ .low = .{ 15, 18, 33 }, .high = .{ 17, 20, 35 } }, bush);

    var bc: BackcountryState = .init(testing_allocator, 4242);
    defer bc.deinit();

    // Place rabbit snare on (19, 19, 32) top face -> lives at (19, 19, 33).
    try expect(bc.placeRabbitSnare(&world, .{ 19, 19, 32 }, .{ 0, 0, 1 }, 0.0, 0.0, 0));
    try expectEqual(@as(usize, 1), bc.traps.items.len);
    try expectEqual(.{ 19, 19, 33 }, bc.traps.items[0].world_pos);
    // Two trunks, one square meter to hide under, and more grass than counts.
    try expect(@abs(bc.traps.items[0].habitat_score - (0.30 + 2.0 * 0.14 + 0.14 + 0.16)) < 1.0e-5);
    // There is no room for a second one so close, but a meter farther there is.
    try expect(!bc.placeRabbitSnare(&world, .{ 19, 17, 32 }, .{ 0, 0, 1 }, 0.0, 0.0, 0));
    try expect(bc.placeRabbitSnare(&world, .{ 19, 16, 32 }, .{ 0, 0, 1 }, 0.0, 0.0, 0));
    bc.traps.items.len = 1;

    // Standing right beside the trap (< 24 m) delays catch evaluation!
    bc.traps.items[0].next_eval_time_sec = 100.0;
    bc.stepTraps(120.0, &.{.{ 8.0, 6.0, 12.0 }});
    try expectEqual(TrapState.set, bc.traps.items[0].state);
    try expect(bc.traps.items[0].next_eval_time_sec > 150.0);

    // Hike 2 km away (completely outside loaded chunks!) and harvest 5 times to test depletion.
    const far_hiker: [3]f64 = .{ 2048.0, 2048.0, 40.0 };
    var sim_t: f64 = 200.0;
    var catches: usize = 0;
    var iter: usize = 0;
    while (iter < 120 and catches < 5) : (iter += 1) {
        sim_t += 160.0;
        bc.stepTraps(sim_t, &.{far_hiker});
        if (bc.traps.items[0].state == .caught) {
            catches += 1;
            bc.traps.items[0].state = .set;
            bc.traps.items[0].next_eval_time_sec = sim_t + 100.0;
        } else if (bc.traps.items[0].state == .sprung_empty) {
            bc.traps.items[0].state = .set;
            bc.traps.items[0].next_eval_time_sec = sim_t + 100.0;
        }
    }
    try expect(catches >= 4);
    const cell_key: [2]i32 = .{ 0, 0 };
    const depleted_yield: f32 = bc.eco_cells.get(cell_key).?.yield_factor;
    try expect(depleted_yield <= 0.35);

    // Leave valley untouched for 6 in-game days (6 * 1200 s) -> ecological yield recovers cleanly!
    bc.traps.items[0].state = .set;
    bc.traps.items[0].next_eval_time_sec = sim_t + 7200.0;
    bc.stepTraps(sim_t + 7200.0, &.{far_hiker});
    const recovered_yield: f32 = bc.eco_cells.get(cell_key).?.yield_factor;
    try expect(recovered_yield > depleted_yield + 0.40);
}

test "B4.2 alpine weather smoothly modulates precipitation and wind without NaN" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    var bc: BackcountryState = .init(testing_allocator, 777);
    defer bc.deinit();
    bc.weather.kind = .bluebird;
    bc.weather.target_kind = .mountain_rain;
    bc.weather.transition_t = 0.0;
    bc.weather.next_change_sec = 999.0;

    // Step 40 seconds in low valley -> rain intensity ramps smoothly into (0.5..1.0].
    var s: usize = 0;
    while (s < 40) : (s += 1) {
        bc.stepWeather(&world, .{ 6.0, 6.0, 12.0 }, 1.0);
    }
    try expect(bc.rain_intensity > 0.55);
    try expect(bc.weather.snow_intensity < 0.05);

    // Move to high alpine altitude (z = 85 m) during precipitation -> switches cleanly to snow!
    s = 0;
    while (s < 10) : (s += 1) {
        bc.stepWeather(&world, .{ 6.0, 6.0, 85.0 }, 1.0);
    }
    try expect(bc.weather.snow_intensity > 0.50);
    try expect(bc.wind_speed > 0.40);
}

test "B4.3 backcountry.bin round-trips inside .cubyzsave v1, preserves backward-compat, and rejects bad CRC" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();

    const spruce: voxel.Block = .{ .typ = block_reg.built_ins.spruce_log, .data = 0 };
    const grass: voxel.Block = .{ .typ = block_reg.built_ins.grass, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 18, 18, 33 }, .high = .{ 20, 20, 38 } }, spruce);
    try world.setBlocks(&vfs, .{ .low = .{ 24, 18, 32 }, .high = .{ 26, 20, 32 } }, grass);

    var phys_a: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_a.deinit();
    var bc_a: BackcountryState = .init(testing_allocator, 1337);
    defer bc_a.deinit();

    // Populate burning firewood, cooking rabbit, trail flag, cairn, trap, eco cell, and vitals.
    const wid: u32 = try bc_a.spawnFirewood(
        &phys_a,
        &item_reg,
        .log,
        .{ 5.2, 5.2, 11.2 },
        physics.quat_identity,
        .{ 0.0, 0.0, 0.0 },
        0.04,
        .{ 0, 0 },
        3,
    );
    try expect(bc_a.trySeedFireElement(wid, .{ 0.12, 0.0, 0.04 }, 0.82, 0.05));
    _ = try bc_a.spawnCookingFood(
        &phys_a,
        &item_reg,
        .rabbit,
        .{ 5.6, 5.2, 11.2 },
        physics.quat_identity,
        .{ 0, 0, 0 },
        0.65,
    );
    try expectEqual(PlaceFlagOutcome.placed, bc_a.placeTrailFlag(&world, .{ 20, 19, 35 }, .{ 1, 0, 0 }, 2));
    try expect(bc_a.placeOrStackCairn(&world, .{ 22, 24, 32 }));
    try expect(bc_a.placeOrStackCairn(&world, .{ 22, 24, 32 }));
    try expect(bc_a.placeRabbitSnare(&world, .{ 25, 19, 32 }, .{ 0, 0, 1 }, 0.5, 42.0, 0));
    try bc_a.eco_cells.put(testing_allocator, .{ 0, 0 }, .{ .yield_factor = 0.42, .last_update_sec = 400.0 });
    try bc_a.gathered_scatter.put(testing_allocator, .{ 0, 0 }, 0b10101);
    bc_a.vitals.needs.hunger.level = 0.48;
    bc_a.vitals.needs.cold.level = 0.31;
    bc_a.vitals.days_survived = 3;

    // Encode backcountry.bin, store inside VFS, export .cubyzsave v1, and re-import!
    const encoded_bc: []u8 = try bc_a.encodeBackcountryBin(testing_allocator);
    defer testing_allocator.free(encoded_bc);
    try vfs.writeFile("backcountry.bin", encoded_bc);

    // Hunger, cold, how wet one was, and the days. An older world opens as it was only while each stands in its place.
    const vitals_words: [4]u32 = @bitCast(encoded_bc[42..58].*);
    try expectEqual([4]u32{ @bitCast(@as(f32, 0.48)), @bitCast(@as(f32, 0.31)), 0, 3 }, vitals_words);

    const archive: []u8 = try world_sim.exportWorldArchive(testing_allocator, &world, &vfs, "AlpineHike");
    defer testing_allocator.free(archive);

    var restored_vfs: world_sim.VirtualFs = .initMemory(testing_allocator);
    defer restored_vfs.deinit();
    const info: world_sim.WorldArchiveInfo = try world_sim.importWorldArchive(
        testing_allocator,
        &restored_vfs,
        archive,
    );
    try expectEqual(@as(u64, 1337), info.world_seed);

    const restored_bin: []u8 = try restored_vfs.readFileAlloc(testing_allocator, "backcountry.bin");
    defer testing_allocator.free(restored_bin);

    var phys_b: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_b.deinit();
    var bc_b: BackcountryState = .init(testing_allocator, 1337);
    defer bc_b.deinit();
    try bc_b.decodeBackcountryBin(restored_bin, &phys_b, &item_reg);

    try expectEqual(@as(usize, 1), bc_b.firewoods.items.len);
    try expectEqual(@as(usize, 1), bc_b.activeFireElementCount());
    try expectEqual(@as(usize, 1), bc_b.cooking_bodies.items.len);
    try expectEqual(@as(usize, 1), bc_b.trail_flags.items.len);
    try expectEqual(.{ 18, 18, 35 }, bc_b.trail_flags.items[0].trunk.low);
    try expectEqual(.{ 20, 20, 35 }, bc_b.trail_flags.items[0].trunk.high);
    try expectEqual(@as(u16, 2), bc_b.trail_flags.items[0].placed_day);
    try expectEqual(@as(usize, 1), bc_b.stone_cairns.items.len);
    try expectEqual(.{ 22, 24, 32 }, bc_b.stone_cairns.items[0].base_block);
    try expectEqual(@as(u8, 2), bc_b.stone_cairns.items[0].stone_count);
    try expectEqual(@as(usize, 1), bc_b.traps.items.len);
    try expectEqual(.{ 25, 19, 33 }, bc_b.traps.items[0].world_pos);
    try expect(@abs(bc_b.eco_cells.get(.{ 0, 0 }).?.yield_factor - 0.42) < 0.001);
    try expectEqual(@as(u64, 0b10101), bc_b.gathered_scatter.get(.{ 0, 0 }).?);
    try expect(@abs(bc_b.vitals.needs.hunger.level - 0.48) < 0.001);
    try expect(@abs(bc_b.vitals.needs.cold.level - 0.31) < 0.001);
    try expectEqual(@as(u32, 3), bc_b.vitals.days_survived);

    // Corrupt a payload byte -> CRC32 verification MUST reject cleanly without leaking or panicking!
    restored_bin[restored_bin.len - 1] ^= 0x5A;
    var bc_bad: BackcountryState = .init(testing_allocator, 1337);
    defer bc_bad.deinit();
    try expectError(error.InvalidBackcountryArchive, bc_bad.decodeBackcountryBin(restored_bin, &phys_b, &item_reg));
}

test "a fish trap sinks to the bed of a brook, and a roof shelters from the rain from ten meters above" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    var bc: BackcountryState = .init(testing_allocator, 4242);
    defer bc.deinit();

    // A brook two blocks deep, on pebbles, and beside it a pool of six.
    const water: voxel.Block = .{ .typ = block_reg.built_ins.water, .data = 0 };
    const pebbles: voxel.Block = .{ .typ = block_reg.built_ins.river_pebbles, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 12, 12, 30 }, .high = .{ 20, 20, 30 } }, pebbles);
    try world.setBlocks(&vfs, .{ .low = .{ 12, 12, 31 }, .high = .{ 20, 20, 32 } }, water);
    try world.setBlocks(&vfs, .{ .low = .{ 30, 30, 27 }, .high = .{ 35, 35, 32 } }, water);
    // Aimed at the water, and at its bed.
    try expect(bc.placeFishTrap(&world, .{ 13, 13, 32 }, .{ 13, 13, 33 }, 0.0, 0.0, 0));
    try expect(bc.placeFishTrap(&world, .{ 18, 18, 30 }, .{ 18, 18, 31 }, 0.0, 0.0, 0));
    try expectEqual(.{ 13, 13, 31 }, bc.traps.items[0].world_pos);
    try expectEqual(.{ 18, 18, 31 }, bc.traps.items[1].world_pos);
    try expectEqual(@as(f32, 0.92), bc.traps.items[0].habitat_score);
    // Too deep, and too near to another.
    try expect(!bc.placeFishTrap(&world, .{ 32, 32, 32 }, .{ 32, 32, 33 }, 0.0, 0.0, 0));
    try expect(!bc.placeFishTrap(&world, .{ 14, 15, 32 }, .{ 14, 15, 33 }, 0.0, 0.0, 0));

    // A roof whose lower side is ten meters above the ground, and one a block higher.
    const stone: voxel.Block = .{ .typ = block_reg.built_ins.stone, .data = 0 };
    try world.setBlocks(&vfs, .{ .low = .{ 24, 12, 63 }, .high = .{ 24, 12, 63 } }, stone);
    try world.setBlocks(&vfs, .{ .low = .{ 27, 12, 64 }, .high = .{ 27, 12, 64 } }, stone);
    try expectEqual(@as(f32, 0.85), computeOverheadShelter(&world, voxel.middleOf(.{ 24, 12, 33 })));
    try expectEqual(@as(f32, 0.0), computeOverheadShelter(&world, voxel.middleOf(.{ 27, 12, 33 })));
}

test "a campfire whose land is away burns on, and lies there as before once the land is back" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 12.0, 12.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 1337);
    defer bc.deinit();
    const flat: Quat = physics.quat_identity;
    const camp: u32 =
        try bc.spawnFirewood(&phys_world, &item_reg, .log, .{ 5.0, 5.0, 11.1 }, flat, @splat(0.0), 0.0, .{ 0, 0 }, 255);
    const beside: [3]f64 = .{ 6.0, 5.0, 11.1 };
    const other: u32 =
        try bc.spawnFirewood(&phys_world, &item_reg, .twig, beside, flat, @splat(0.0), 0.0, .{ 0, 0 }, 255);
    try expect(bc.trySeedFireElement(camp, .{ 0.0, 0.0, 0.04 }, 0.9, 0.05));
    for (0..60) |_| {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    bc.syncFirewoodStasis(&phys_world, &item_reg, true);
    try expect(!bc.findWoodByIdConst(camp).?.dormant and !bc.findWoodByIdConst(other).?.dormant);
    const before: [3]f64 = bc.findWoodByIdConst(camp).?.world_pos;

    // The columns around the camp go.
    for (0..9) |which| {
        const layer: i32 = _i32(which) - 3;
        _ = try world.evictChunk(&vfs, .{ .world_x = 0, .world_y = 0, .world_z = layer * voxel.chunk_size });
    }
    _ = world.grounds.remove(.{ .world_x = 0, .world_y = 0, .world_z = 0 });
    bc.syncFirewoodStasis(&phys_world, &item_reg, false);
    try expect(!bc.findWoodByIdConst(camp).?.dormant);
    bc.syncFirewoodStasis(&phys_world, &item_reg, true);
    try expect(bc.findWoodByIdConst(camp).?.dormant and bc.findWoodByIdConst(other).?.dormant);
    try expectEqual(@as(u32, 0), bc.findWoodByIdConst(camp).?.phys_entity_id);
    try expectEqual(before, bc.findWoodByIdConst(camp).?.world_pos);

    // Its fire burns on and spreads along the log, which is what can be seen of the camp from afar.
    try expectEqual(@as(usize, 1), bc.activeFireElementCount());
    for (0..50) |_| {
        bc.stepFireElements(&world, &phys_world, 0.20);
    }
    try expect(bc.activeFireElementCount() > 1);
    var boxes: [4]entities_fx.OrientedBoxInstance = undefined;
    var box_count: usize = 0;
    bc.emitTier1Boxes(&phys_world, &boxes, &box_count);
    try expectEqual(@as(usize, 1), box_count);

    // The land comes back, with the stone floor that was made in it.
    try world.restoreSavedChunks(&vfs, .{ .world_x = 0, .world_y = 0, .world_z = 0 });
    for (0..3) |which| {
        const layer: i32 = _i32(which);
        _ = try world.getOrGenerateChunk(
            &vfs,
            .{ .world_x = 0, .world_y = 0, .world_z = layer * voxel.chunk_size },
        );
    }
    bc.syncFirewoodStasis(&phys_world, &item_reg, true);
    try expect(!bc.findWoodByIdConst(camp).?.dormant and !bc.findWoodByIdConst(other).?.dormant);
    for (0..60) |_| {
        try phys_world.stepSimulation(&world, .{}, 1.0 / 60.0);
    }
    bc.syncFirewoodStasis(&phys_world, &item_reg, false);
    for (before, bc.findWoodByIdConst(camp).?.world_pos) |expected, actual| {
        try expect(@abs(expected - actual) < 0.02);
    }

    // Left far behind, it burns down to its coals, with most of the log left.
    phys_world.player.position = vec(5.0 + _f32(left_fire_radius_m) + 1.0, 5.0, 13.0);
    for (0..300) |_| {
        bc.stepFireElements(&world, &phys_world, 0.20);
    }
    try expectEqual(@as(usize, 0), bc.activeFireElementCount());
    try expect(bc.findWoodByIdConst(camp).?.char_ratio < 0.5);
}

test "every stick of the forest floor is strewn once, and stays away once it was taken" {
    const gpa: Allocator = testing_allocator;
    var block_reg: voxel.BlockRegistry = .init(gpa);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();
    var item_reg: items.ItemRegistry = .init(gpa);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);
    const seed: u64 = 0x5A17_C0B12;
    var world: world_sim.ServerWorld = .init(gpa, seed, &block_reg, &item_reg);
    defer world.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();
    // One cell of the forest floor in thick woods, three by three columns.
    const cell: [2]i32 = .{ -21, -4 };
    const middle_m: [3]f64 = .{ _f64(cell[0] * 32 + 16), _f64(cell[1] * 32 + 16), 40.0 };
    var phys_world: physics.VoxelPhysicsWorld = try .init(gpa, &world, middle_m);
    defer phys_world.deinit();
    var bc: BackcountryState = .init(gpa, seed);
    defer bc.deinit();

    var columns: [9]voxel.ChunkPosition = undefined;
    for (&columns, 0..) |*column, which| {
        column.* = .{
            .world_x = cell[0] * scatter_cell_width + _i32(which / 3) * voxel.chunk_size,
            .world_y = cell[1] * scatter_cell_width + _i32(which % 3) * voxel.chunk_size,
            .world_z = 0,
        };
        _ = try world.getOrGenerateChunk(&vfs, column.*);
        const ground: voxel.GroundSpan = world.groundOf(column.*).?;
        var layer: i32 = @divFloor(ground.low, voxel.chunk_size);
        while (layer * voxel.chunk_size <= ground.high) : (layer += 1) {
            _ = try world.getOrGenerateChunk(&vfs, column.beside(.{ 0, 0, layer }));
        }
        bc.populateChunkScatter(&world, &phys_world, &item_reg, column.*);
    }
    const strewn: usize = bc.firewoods.items.len;
    try expect(strewn >= 3);
    var sites: u64 = 0;
    for (bc.firewoods.items) |wood| {
        try expectEqual(cell, wood.scatter_chunk);
        const site: u64 = @as(u64, 1) << @intCast(wood.scatter_bit);
        try expectEqual(@as(u64, 0), sites & site);
        sites |= site;
        // In the open air, with the ground close below.
        const at: [3]f64 = wood.world_pos;
        const place: [3]i32 = voxel.blockAt(at);
        try expect((world.getLoadedBlock(place[0], place[1], place[2]) orelse voxel.Block.air).isAir());
        const floor_z: f64 = entities_fx.findGroundSurfaceZ(&world, at[0], at[1], at[2]);
        try expect(at[2] - floor_z > 0.1 and at[2] - floor_z < 1.2);
    }

    // The columns come once more: nothing is doubled.
    for (columns) |column| {
        bc.populateChunkScatter(&world, &phys_world, &item_reg, column);
    }
    try expectEqual(strewn, bc.firewoods.items.len);

    // One is taken, and one burns down.
    const player: *world_sim.PlayerRecord = try world.addPlayer("Tester");
    const inventory: *items.Inventory = world.inventories.get(player.inventory_id).?;
    const taken: FirewoodRecord = bc.firewoods.items[0];
    const pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(taken.phys_entity_id).?;
    const hit: physics.EntityRayHit = .{
        .entity_id = taken.phys_entity_id,
        .body_index = pose.body_index,
        .kind = taken.size.physKind(),
        .point_local = pose.local_pos,
        .normal = vec(0.0, 0.0, 1.0),
        .distance = 1.0,
    };
    var stripped_bush: ?world_sim.Edit = null;
    var told: ?Taken = null;
    _ = bc.interactWithTarget(&world, &phys_world, &item_reg, inventory, null, hit, &stripped_bush, &told);
    try expectEqual(strewn - 1, bc.firewoods.items.len);
    try expectEqual(null, stripped_bush);
    bc.firewoods.items[0].fuel_sec = 0.0;
    bc.stepFireElements(&world, &phys_world, 0.20);
    try expectEqual(strewn - 2, bc.firewoods.items.len);
    for (columns) |column| {
        bc.populateChunkScatter(&world, &phys_world, &item_reg, column);
    }
    try expectEqual(strewn - 2, bc.firewoods.items.len);

    // The same in a game that starts from what this one has saved.
    const saved: []u8 = try bc.encodeBackcountryBin(gpa);
    defer gpa.free(saved);
    var later_phys: physics.VoxelPhysicsWorld = try .init(gpa, &world, middle_m);
    defer later_phys.deinit();
    var later: BackcountryState = .init(gpa, seed);
    defer later.deinit();
    try later.decodeBackcountryBin(saved, &later_phys, &item_reg);
    for (columns) |column| {
        later.populateChunkScatter(&world, &later_phys, &item_reg, column);
    }
    try expectEqual(strewn - 2, later.firewoods.items.len);
}

/// A way through the world as the player sees it: so far to their right, ahead of them, and up. For the test.
fn seenByPlayer(player: *const physics.VoxelPhysicsWorld, world_dir: Vec) Vec {
    const right: Vec3 = player.horizontalRight();
    const forward: Vec3 = player.horizontalForward();
    return vec(
        world_dir[0] * right[0] + world_dir[1] * right[1],
        world_dir[0] * forward[0] + world_dir[1] * forward[1],
        world_dir[2],
    );
}

/// The most boxes one trap is drawn with (`BackcountryState.emitTier1Boxes`).
const max_trap_boxes: usize = 6;

/// The first trap as the player sees it: for each of its boxes, the way from the bottom of the trap's block to the
/// box's middle, then the box's own x axis. Returns how many boxes there are. For the test.
fn trapSeenByPlayer(
    bc: *const BackcountryState,
    player: *const physics.VoxelPhysicsWorld,
    out_boxes: *[max_trap_boxes][2]Vec,
) usize {
    const trap_pos: [3]i32 = bc.traps.items[0].world_pos;
    const block_bottom: Vec = player.worldToLocal(voxel.floorOf(trap_pos));
    var boxes: [max_trap_boxes]entities_fx.OrientedBoxInstance = undefined;
    var box_count: usize = 0;
    bc.emitTier1Boxes(player, &boxes, &box_count);
    for (boxes[0..box_count], out_boxes[0..box_count]) |box, *out_box| {
        const box_middle: Vec = box.center_pad;
        out_box.* = .{
            seenByPlayer(player, box_middle - block_bottom),
            seenByPlayer(player, rotate(box.quat, vec(1.0, 0.0, 0.0))),
        };
    }
    return box_count;
}

test "one sees the flames through their smoke, and the farther puff is drawn first" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    var player: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer player.deinit();
    var bc: BackcountryState = .init(testing_allocator, 4242);
    defer bc.deinit();

    // A column of smoke over a fire, a puff for every tenth of a second, among the sparks of the same fire.
    const puff_count: usize = 95;
    for (0..puff_count) |which| {
        const age: f32 = 0.1 * _f32(which);
        const place: [3]f64 = .{ 4.0, 9.0, 11.0 + 2.0 * _f64(age) };
        bc.emitParticle(.{ .kind = .smoke, .world_pos = place, .vel = @splat(0.0), .age = age, .max_age = 9.5 });
        bc.emitParticle(.{ .kind = .spark, .world_pos = place, .vel = @splat(0.0), .age = 0.1, .max_age = 1.0 });
    }
    var boxes: [4 * puff_count]entities_fx.OrientedBoxInstance = undefined;
    var box_count: usize = 0;
    bc.emitTier3Particles(&player, &boxes, &box_count);
    try expectEqual(puff_count, box_count);
    for (boxes[0..box_count]) |box| {
        try expectEqual(0.0, box.center_pad[3]);
    }

    const eye: Vec3 = player.eyePositionLocal();
    bc.emitHaze(&player, eye, &boxes, &box_count);
    try expectEqual(2 * puff_count, box_count);
    const flames_z: f32 = player.worldToLocal(.{ 4.0, 9.0, 11.0 })[2];
    var nearest_m: f32 = zm.floatMax(f32);
    var thickest: f32 = 0.0;
    for (boxes[puff_count..box_count]) |box| {
        const away_m: f32 = metersTo(eye, box);
        try expect(away_m <= nearest_m);
        nearest_m = away_m;
        const cover: f32 = 1.0 - box.center_pad[3];
        try expect(cover >= 0.0 and cover < 0.4);
        thickest = @max(thickest, cover);
        // Half a meter above the wood, where the flames end, hardly anything is hidden; nor where a puff ends.
        const above_m: f32 = box.center_pad[2] - flames_z;
        try expect(cover < 0.12 or (above_m > 0.4 and above_m < 14.0));
    }
    try expect(thickest > 0.25);
}

test "a trap looks the same to the player who set it, whichever way they faced" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    var player: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer player.deinit();

    for ([_]TrapKind{ .rabbit_snare, .fish_trap }) |kind| {
        for ([_]TrapState{ .set, .caught, .sprung_empty }) |state| {
            var bc: BackcountryState = .init(testing_allocator, 4242);
            defer bc.deinit();
            try bc.traps.append(testing_allocator, .{
                .id = 1,
                .kind = kind,
                .world_pos = .{ 19, 19, 33 },
                .facing_yaw = 0.0,
                .state = state,
            });
            player.yaw_rad = 0.0;
            var set_facing_north: [max_trap_boxes][2]Vec = undefined;
            const box_count: usize = trapSeenByPlayer(&bc, &player, &set_facing_north);
            try expect(box_count >= 3);

            for ([_]f32{ 0.9, 0.5 * pi, -2.2 }) |player_yaw_rad| {
                player.yaw_rad = player_yaw_rad;
                bc.traps.items[0].facing_yaw = player_yaw_rad;
                var set_turned: [max_trap_boxes][2]Vec = undefined;
                try expectEqual(box_count, trapSeenByPlayer(&bc, &player, &set_turned));
                for (set_facing_north[0..box_count], set_turned[0..box_count]) |expected, actual| {
                    try expectVecApproxEqAbs(expected[0], actual[0], 1.0e-4);
                    try expectVecApproxEqAbs(expected[1], actual[1], 1.0e-4);
                }
            }
        }
    }
}

test "a co-op hiker is drawn facing the way their own player walks" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    const hiker_pos: [3]f64 = .{ 4.0, 4.0, 13.0 };
    var player: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, hiker_pos);
    defer player.deinit();

    for ([_]f32{ 0.0, 0.9, 0.5 * pi, -2.2 }) |player_yaw_rad| {
        // What the hiker's own game does with that yaw, against what the others draw when they receive it.
        player.yaw_rad = player_yaw_rad;
        var fx: entities_fx.WorldFxState = .init(testing_allocator, 99);
        defer fx.deinit();
        fx.upsertRemoteHiker(7, hiker_pos, player_yaw_rad, 0.0, 0.0, 0, 0, "Tester");
        var boxes: [12]entities_fx.OrientedBoxInstance = undefined;
        var box_count: usize = 0;
        fx.emitTier1RemoteHikers(player.floating_origin, &boxes, &box_count);
        try expectEqual(@as(usize, 9), box_count);

        const torso: Vec = boxes[0].center_pad;
        const to_backpack: Vec = seenByPlayer(&player, @as(Vec, boxes[1].center_pad) - torso);
        const to_right_arm: Vec = seenByPlayer(&player, @as(Vec, boxes[6].center_pad) - torso);
        const slim: [3]f32 = entities_fx.person_scale;
        try expectVecApproxEqAbs(vec(0.0, -0.22 * slim[1], to_backpack[2]), to_backpack, 1.0e-4);
        try expectVecApproxEqAbs(vec(0.34 * slim[0], 0.0, to_right_arm[2]), to_right_arm, 1.0e-4);
        // The boxes themselves turn too: the torso's own +Y points ahead.
        const torso_ahead: Vec = seenByPlayer(&player, rotate(boxes[0].quat, vec(0.0, 1.0, 0.0)));
        try expectVecApproxEqAbs(vec(0.0, 1.0, 0.0), torso_ahead, 1.0e-4);
    }
}

test "a co-op hiker stands on the ground, as tall as a player, and is half a meter wide" {
    const feet_m: f32 = 11.0;
    const middle_m: [3]f64 = .{ 4.0, 4.0, _f64(feet_m + entities_fx.player_middle_m) };
    var fx: entities_fx.WorldFxState = .init(testing_allocator, 99);
    defer fx.deinit();
    fx.upsertRemoteHiker(7, middle_m, 0.0, 0.0, 0.0, 0, 0, "Tester");
    var boxes: [12]entities_fx.OrientedBoxInstance = undefined;
    var box_count: usize = 0;
    fx.emitTier1RemoteHikers(.{ 0, 0, 0 }, &boxes, &box_count);
    var low_m: f32 = boxes[0].center_pad[2];
    var high_m: f32 = low_m;
    var aside_m: f32 = 0.0;
    for (boxes[0..box_count]) |box| {
        low_m = @min(low_m, box.center_pad[2] - box.half_pad[2]);
        high_m = @max(high_m, box.center_pad[2] + box.half_pad[2]);
        aside_m = @max(aside_m, @abs(box.center_pad[0] - 4.0) + box.half_pad[0]);
    }
    const player_height_m: f32 = 2.0 * (physics.player_stand_half_height + physics.player_radius);
    try expect(@abs(low_m - feet_m) < 0.015);
    try expect(@abs(high_m - feet_m - player_height_m) < 0.015);
    try expect(aside_m > 0.2 and aside_m < 0.25);

    // The name stands over the head, and comes down with it when the hiker crouches (flag 1).
    for ([_]u8{ 0, 1 }) |flags| {
        fx.upsertRemoteHiker(7, middle_m, 0.0, 0.0, 0.0, flags, 0, "Tester");
        box_count = 0;
        fx.emitTier1RemoteHikers(.{ 0, 0, 0 }, &boxes, &box_count);
        var top_m: f32 = feet_m;
        for (boxes[0..box_count]) |box| {
            top_m = @max(top_m, box.center_pad[2] + box.half_pad[2]);
        }
        try expect(@abs(_f32(fx.remote_hikers[0].headTop()[2]) - top_m) < 0.001);
    }
}

/// The middle of the face of `box` that its local axis `axis` (0 x, 1 y, 2 z) leaves through, on the side of `sign`.
/// For the test.
fn boxFaceMiddle(box: entities_fx.OrientedBoxInstance, axis: usize, sign: f32) Vec {
    var to_face: [4]f32 = @splat(0.0);
    to_face[axis] = sign * box.half_pad[axis];
    return @as(Vec, box.center_pad) + rotate(box.quat, to_face);
}

test "a snare holds together, set and sprung: its sapling meets its stake and its noose" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    var player: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer player.deinit();

    for ([_]TrapState{ .set, .sprung_empty }) |state| {
        var bc: BackcountryState = .init(testing_allocator, 4242);
        defer bc.deinit();
        try bc.traps.append(testing_allocator, .{
            .id = 1,
            .kind = .rabbit_snare,
            .world_pos = .{ 19, 19, 33 },
            .facing_yaw = 0.7,
            .state = state,
        });
        var boxes: [max_trap_boxes]entities_fx.OrientedBoxInstance = undefined;
        var box_count: usize = 0;
        bc.emitTier1Boxes(&player, &boxes, &box_count);
        try expectEqual(@as(usize, 3), box_count);

        const stake_top: Vec = boxFaceMiddle(boxes[0], 2, 1.0);
        const noose_top: Vec = boxFaceMiddle(boxes[2], 2, 1.0);
        const sapling_start: Vec = boxFaceMiddle(boxes[1], 0, -1.0);
        const sapling_end: Vec = boxFaceMiddle(boxes[1], 0, 1.0);
        const sapling_half_thickness: f32 = boxes[1].half_pad[2];
        for ([_]Vec{ stake_top, noose_top }) |joint| {
            // The joint lies inside the sapling.
            const nearest: Vec = closestPointOnSegment(sapling_start, sapling_end, joint);
            try expect(length3(joint - nearest) < sapling_half_thickness);
        }
    }
}

/// Two games in one world, for the tests: a host's, and that of a guest who has just joined.
const TwoGames = struct {
    block_reg: voxel.BlockRegistry,
    item_reg: items.ItemRegistry,
    world: world_sim.ServerWorld,
    vfs: world_sim.VirtualFs,
    host_phys: physics.VoxelPhysicsWorld,
    host: BackcountryState,
    guest_phys: physics.VoxelPhysicsWorld,
    guest: BackcountryState,

    /// The first number that the guest gives.
    const guests_first: u32 = (1 << 31) + (1 << 20);

    fn begin(self: *TwoGames) !void {
        const stands_at: [3]f64 = .{ 4.0, 4.0, 13.0 };
        self.block_reg = voxel.BlockRegistry.init(testing_allocator);
        self.item_reg = items.ItemRegistry.init(testing_allocator);
        try buildFlatStoneTestWorld(testing_allocator, &self.block_reg, &self.item_reg, &self.world, &self.vfs);
        self.host_phys = try physics.VoxelPhysicsWorld.init(testing_allocator, &self.world, stands_at);
        self.host = BackcountryState.init(testing_allocator, 1337);
        self.guest_phys = try physics.VoxelPhysicsWorld.init(testing_allocator, &self.world, stands_at);
        self.guest = BackcountryState.init(testing_allocator, 1337);
        self.guest.numberThingsFrom(guests_first);
        self.guest.is_guest = true;
    }

    fn end(self: *TwoGames) void {
        self.guest.deinit();
        self.guest_phys.deinit();
        self.host.deinit();
        self.host_phys.deinit();
        self.vfs.deinit();
        self.world.deinit();
        self.item_reg.deinit();
        self.block_reg.deinit();
    }

    /// Lays a piece of wood down on the stone, in the host's game.
    fn layDown(self: *TwoGames, size: FirewoodSize, x_m: f64, y_m: f64) !u32 {
        const flat: Quat = physics.quat_identity;
        const place: [3]f64 = .{ x_m, y_m, 11.1 };
        return self.host.spawnFirewood(
            &self.host_phys,
            &self.item_reg,
            size,
            place,
            flat,
            @splat(0.0),
            0.04,
            .{ 0, 0 },
            255,
        );
    }

    /// The host tells the guest of its camp.
    fn tell(self: *TwoGames) !void {
        const camp: []u8 = try self.host.encodeCamp(testing_allocator, &self.host_phys);
        defer testing_allocator.free(camp);
        try self.guest.followHost(camp, &self.guest_phys, &self.item_reg);
    }

    /// Both games go on for so many frames, sixty a second.
    fn play(self: *TwoGames, frames: usize) !void {
        const dt: f32 = 1.0 / 60.0;
        for (0..frames) |_| {
            try self.host_phys.stepSimulation(&self.world, .{}, dt);
            self.host.step(&self.world, &self.host_phys, &self.item_reg, null, 0, false, dt);
            try self.guest_phys.stepSimulation(&self.world, .{}, dt);
            self.guest.step(&self.world, &self.guest_phys, &self.item_reg, null, 0, false, dt);
        }
    }

    /// The guest's eye on the middle of a piece of wood, at arm's length.
    fn lookAt(self: *TwoGames, wood: FirewoodRecord) physics.EntityRayHit {
        const pose: physics.DynamicBodyPose = self.guest_phys.findDynamicBodyPose(wood.phys_entity_id).?;
        return .{
            .entity_id = wood.phys_entity_id,
            .body_index = pose.body_index,
            .kind = wood.size.physKind(),
            .point_local = pose.local_pos,
            .normal = vec(0.0, 0.0, 1.0),
            .distance = 1.0,
        };
    }

    /// How far a piece of the guest's wood lies from `place_m`, in meters.
    fn guestsWoodIsOff(self: *TwoGames, wood_id: u32, place_m: [3]f64) f64 {
        const wood: *const FirewoodRecord = self.guest.findWoodByIdConst(wood_id).?;
        const at: [3]f64 = self.guest_phys.findDynamicBodyPose(wood.phys_entity_id).?.world_pos;
        const off: [3]f64 = .{ at[0] - place_m[0], at[1] - place_m[1], at[2] - place_m[2] };
        return @sqrt(off[0] * off[0] + off[1] * off[1] + off[2] * off[2]);
    }
};

test "a guest keeps their hunger, their hands and one body for each thing while the host tells of its camp" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const guest: *BackcountryState = &games.guest;

    const twig: u32 = try games.layDown(.twig, 3.0, 6.0);
    for (1..12) |which| {
        _ = try games.layDown(.branch, 3.0 + 0.8 * _f64(which), 6.0);
    }
    _ = try games.host.spawnCookingFood(
        &games.host_phys,
        &games.item_reg,
        .trout,
        .{ 5.0, 8.0, 11.2 },
        physics.quat_identity,
        @splat(0.0),
        0.3,
    );
    games.host.vitals.needs.hunger.level = 0.1;
    guest.vitals.needs.hunger.level = 0.7;
    guest.active_flag_color = .blue;
    guest.drop_lengthwise = true;

    // Twelve seconds: the guest spins the bow drill on the twig, and then it burns.
    var lit_after: ?usize = null;
    for (0..60 * 12) |frame| {
        if (frame % 30 == 0) {
            try games.tell();
        }
        const wood: FirewoodRecord = guest.findWoodByIdConst(twig).?.*;
        const hit: physics.EntityRayHit = games.lookAt(wood);
        if (lit_after == null and guest.stepBowDrill(&games.guest_phys, hit, true, 1.0 / 60.0)) {
            lit_after = frame;
            const point: WoodPoint = guest.pointOnWood(&games.guest_phys, hit).?;
            try games.host.holdFireTo(guest.firewoods.items[point.index], point.local, true);
        }
        try games.play(1);
    }
    try expect(lit_after != null and lit_after.? < 200);
    try expect(games.host.activeFireElementCount() > 0);
    try expect(guest.activeFireElementCount() > 0);
    try expect(guest.particles.items.len > 0);

    try expectEqual(@as(usize, 12), guest.firewoods.items.len);
    try expectEqual(@as(usize, 1), guest.cooking_bodies.items.len);
    try expectEqual(@as(usize, 13), games.guest_phys.dynamic_bodies.items.len);
    try expect(guest.vitals.needs.hunger.level >= 0.7 and games.host.vitals.needs.hunger.level < 0.2);
    try expectEqual(FlagColor.blue, guest.active_flag_color);
    try expect(guest.drop_lengthwise);
}

test "what one player takes or burns is gone for the others too, and does not come back" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const guest: *BackcountryState = &games.guest;
    const player: *world_sim.PlayerRecord = try games.world.addPlayer("Tester");
    const pack: *items.Inventory = games.world.inventories.get(player.inventory_id).?;

    const first: u32 = try games.layDown(.log, 5.0, 6.0);
    const second: u32 = try games.layDown(.log, 7.0, 6.0);
    const third: u32 = try games.layDown(.twig, 9.0, 6.0);
    try games.tell();
    try expectEqual(@as(usize, 3), games.guest_phys.dynamic_bodies.items.len);

    // The guest takes one, and tells.
    var bush: ?world_sim.Edit = null;
    var told: ?Taken = null;
    const hit: physics.EntityRayHit = games.lookAt(guest.findWoodByIdConst(first).?.*);
    _ = guest.interactWithTarget(&games.world, &games.guest_phys, &games.item_reg, pack, null, hit, &bush, &told);
    try expectEqual(@as(u32, 1), pack.countBaseItem(games.item_reg.built_ins.firewood_log));
    games.host.takeOut(&games.host_phys, told.?, 0.0);
    try games.tell();
    try expectEqual(null, guest.findWoodByIdConst(first));
    try expectEqual(@as(usize, 2), games.host_phys.dynamic_bodies.items.len);
    try expectEqual(@as(usize, 2), games.guest_phys.dynamic_bodies.items.len);

    // The host takes one.
    const mine: FirewoodRecord = games.host.findWoodByIdConst(second).?.*;
    games.host.takeOut(&games.host_phys, .{ .wood = mine }, 0.0);
    try games.tell();
    try expectEqual(null, guest.findWoodByIdConst(second));

    // The last one burns down: first the host's, whatever the guest's game makes of it.
    games.host.findWoodById(third).?.fuel_sec = 1.0;
    try games.tell();
    guest.findWoodById(third).?.fuel_sec = 0.0;
    guest.stepFireElements(&games.world, &games.guest_phys, 0.2);
    try expect(guest.findWoodByIdConst(third) != null);
    games.host.findWoodById(third).?.fuel_sec = 0.0;
    games.host.stepFireElements(&games.world, &games.host_phys, 0.2);
    try games.tell();
    try expectEqual(@as(usize, 0), guest.firewoods.items.len);
    try expectEqual(@as(usize, 0), games.guest_phys.dynamic_bodies.items.len);
    try expectEqual(@as(u64, 1), guest.burnout_events_total);
}

test "strewn wood is the same piece in both games, also where the host has not been yet" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const guest: *BackcountryState = &games.guest;
    const flat: Quat = physics.quat_identity;
    const cell: [2]i32 = .{ 0, 0 };
    const here: [3]f64 = .{ 5.0, 6.0, 11.1 };
    const there: [3]f64 = .{ 8.0, 6.0, 11.1 };
    const still: [3]f32 = @splat(0.0);
    const item_reg: *const items.ItemRegistry = &games.item_reg;
    const known: u32 =
        try games.host.spawnFirewood(&games.host_phys, item_reg, .twig, here, flat, still, 0.0, cell, 3);
    _ = try guest.spawnFirewood(&games.guest_phys, item_reg, .twig, here, flat, still, 0.0, cell, 3);
    const lonely: u32 =
        try guest.spawnFirewood(&games.guest_phys, item_reg, .twig, there, flat, still, 0.0, cell, 5);
    const body: u32 = guest.firewoods.items[0].phys_entity_id;
    try expect(lonely > TwoGames.guests_first);

    // The one that both have takes the host's number and keeps its body, and the drill stays on it. The other one is
    // left as it is.
    guest.bow_drill_target_wood_id = guest.firewoods.items[0].wood_id;
    try games.tell();
    try expectEqual(known, guest.bow_drill_target_wood_id);
    try expectEqual(@as(usize, 2), guest.firewoods.items.len);
    try expectEqual(@as(usize, 2), games.guest_phys.dynamic_bodies.items.len);
    try expectEqual(body, guest.findWoodByIdConst(known).?.phys_entity_id);

    // The guest holds a match to the one that the host has yet to see: it gets warm, and glows for a moment. With the
    // next match it burns, in both games from then on.
    try games.host.holdFireTo(guest.findWoodByIdConst(lonely).?.*, .{ 0.1, 0.0, 0.0 }, false);
    try expectEqual(@as(usize, 2), games.host.firewoods.items.len);
    try expectEqual(match_heat, games.host.findWoodByIdConst(lonely).?.surface_heat);
    try expectEqual(@as(f32, 0.14), games.host.fire_elements[0].intensity);
    try games.host.holdFireTo(guest.findWoodByIdConst(lonely).?.*, .{ 0.1, 0.0, 0.0 }, true);
    try expectEqual(@as(usize, 2), games.host.firewoods.items.len);
    for (0..10) |_| {
        games.host.stepFireElements(&games.world, &games.host_phys, 0.2);
    }
    try expect(games.host.fire_elements[0].intensity > 0.3);
    try games.tell();
    try expectEqual(@as(usize, 2), guest.firewoods.items.len);
    try expectEqual(@as(usize, 2), games.guest_phys.dynamic_bodies.items.len);
    try expect(guest.isWoodTooHotToPickup(lonely));

    // The host takes the one that both have.
    games.host.takeOut(&games.host_phys, .{ .wood = games.host.findWoodByIdConst(known).?.* }, 0.0);
    try games.tell();
    try expectEqual(@as(usize, 1), guest.firewoods.items.len);

    // The guest takes a third, from a site that the host never saw: nobody finds it again.
    const late: u32 = try guest.spawnFirewood(&games.guest_phys, item_reg, .log, here, flat, still, 0.0, cell, 6);
    const gone: FirewoodRecord = guest.findWoodByIdConst(late).?.*;
    games.host.takeOut(&games.host_phys, .{ .wood = gone }, 0.0);
    try games.tell();
    try expectEqual(null, guest.findWoodByIdConst(late));
    try expect(guest.isGathered(gone));
    try games.host.holdFireTo(gone, .{ 0.0, 0.0, 0.0 }, true);
    try expectEqual(@as(usize, 1), games.host.firewoods.items.len);
}

test "wood lies where it lies still at the host, unless the host has no land there" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const log: u32 = try games.layDown(.log, 6.0, 6.0);
    try games.tell();
    try games.play(60 * 5);
    const hosts: *FirewoodRecord = games.host.findWoodById(log).?;
    try expect(games.host_phys.liesStill(hosts.phys_entity_id));
    const lies_at: [3]f64 = hosts.world_pos;
    const guests_body: u32 = games.guest.findWoodByIdConst(log).?.phys_entity_id;
    const flat: Quat = physics.quat_identity;

    // A little aside it stays, for the eye to see no jump.
    games.guest_phys.putBodyAt(guests_body, .{ lies_at[0] + 0.1, lies_at[1], lies_at[2] }, flat, 0.0);
    try games.tell();
    try expect(games.guestsWoodIsOff(log, lies_at) > 0.09);
    // Pushed away it comes back, and so it does when only turned.
    games.guest_phys.putBodyAt(guests_body, .{ lies_at[0] + 1.0, lies_at[1], lies_at[2] }, flat, 0.0);
    try games.tell();
    try expect(games.guestsWoodIsOff(log, lies_at) < 0.001);
    const across: Quat = quatFromAxisAngle(vec(0.0, 0.0, 1.0), 0.5 * pi);
    games.guest_phys.putBodyAt(guests_body, .{ lies_at[0] + 0.1, lies_at[1], lies_at[2] }, across, 0.0);
    try games.tell();
    const turn: Quat = games.guest_phys.findDynamicBodyPose(guests_body).?.rot;
    try expect(@abs(dot3(rotate(turn, vec(1.0, 0.0, 0.0)), rotate(hosts.rot, vec(1.0, 0.0, 0.0)))) > 0.999);

    // While it still falls at the host, it stays here.
    hosts.world_pos[2] += 1.0;
    games.host_phys.putBodyAt(hosts.phys_entity_id, hosts.world_pos, flat, 0.0);
    try games.tell();
    try expect(games.guestsWoodIsOff(log, lies_at) < 0.001);

    // The guest is far from the host, who has the wood hang where it was let go.
    _ = games.host_phys.removeDynamicBodyById(hosts.phys_entity_id);
    hosts.phys_entity_id = 0;
    hosts.dormant = true;
    hosts.world_pos[2] += 1.2;
    try games.tell();
    try expect(games.guestsWoodIsOff(log, lies_at) < 0.001);
}

test "a trap that a guest empties is set again, and of two flags on a trunk only the one goes that was untied" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const host: *BackcountryState = &games.host;
    const grass: voxel.Block = .fromType(games.block_reg.built_ins.grass);
    const spruce: voxel.Block = .fromType(games.block_reg.built_ins.spruce_log);
    try games.world.setBlocks(&games.vfs, .{ .low = .{ 24, 18, 32 }, .high = .{ 26, 20, 32 } }, grass);
    try games.world.setBlocks(&games.vfs, .{ .low = .{ 18, 18, 33 }, .high = .{ 20, 20, 38 } }, spruce);
    try expect(host.placeRabbitSnare(&games.world, .{ 25, 19, 32 }, .{ 0, 0, 1 }, 0.5, 42.0, 0));
    const trap_at: [3]i32 = host.traps.items[0].world_pos;

    for ([_]TrapState{ .caught, .sprung_empty }) |found| {
        host.traps.items[0].state = found;
        host.takeOut(&games.host_phys, .{ .trap = .{ .world_pos = trap_at, .state = found } }, 1000.0);
        try expectEqual(TrapState.set, host.traps.items[0].state);
        try expect(host.traps.items[0].next_eval_time_sec > 1099.0);
    }
    host.takeOut(&games.host_phys, .{ .trap = .{ .world_pos = trap_at, .state = .set } }, 1000.0);
    try expectEqual(@as(usize, 0), host.traps.items.len);

    try expectEqual(PlaceFlagOutcome.placed, host.placeTrailFlag(&games.world, .{ 20, 19, 35 }, .{ 1, 0, 0 }, 2));
    try expectEqual(PlaceFlagOutcome.placed, host.placeTrailFlag(&games.world, .{ 18, 19, 35 }, .{ -1, 0, 0 }, 2));
    const flag: TrailFlag = host.trail_flags.items[1];
    host.takeOut(&games.host_phys, .{ .flag = .{ .trunk_low = flag.trunk.low, .face = flag.face } }, 0.0);
    try expectEqual(@as(usize, 1), host.trail_flags.items.len);
    try expectEqual(voxel.Neighbor.pos_x, host.trail_flags.items[0].face);
    try games.tell();
    try expectEqual(@as(usize, 1), games.guest.trail_flags.items.len);
}

test "a friend's world that was saved counts its wood from one again, and its flames stay on their wood" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const flat: Quat = physics.quat_identity;
    const still: [3]f32 = @splat(0.0);
    for ([_]FirewoodSize{ .twig, .branch, .log }, 0..) |size, which| {
        const place: [3]f64 = .{ 5.0 + 2.0 * _f64(which), 6.0, 11.1 };
        _ = try games.guest.spawnFirewood(
            &games.guest_phys,
            &games.item_reg,
            size,
            place,
            flat,
            still,
            0.0,
            .{ 0, 0 },
            255,
        );
    }
    const burning: u32 = games.guest.firewoods.items[1].wood_id;
    try expect(games.guest.trySeedFireElement(burning, .{ 0.1, 0.0, 0.0 }, 0.8, 0.05));
    const saved: []u8 = try games.guest.encodeBackcountryBin(testing_allocator);
    defer testing_allocator.free(saved);
    try games.host.decodeBackcountryBin(saved, &games.host_phys, &games.item_reg);
    for (games.host.firewoods.items, 1..) |wood, number| {
        try expectEqual(number, wood.wood_id);
        try expectEqual(number == 2, games.host.isWoodTooHotToPickup(wood.wood_id));
    }
    try expectEqual(@as(u32, 4), games.host.next_wood_id);
}

test "a fire goes on burning while anybody is near it" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const host: *BackcountryState = &games.host;
    const log: u32 = try games.layDown(.log, 5.0, 6.0);
    try expect(host.trySeedFireElement(log, .{ 0.0, 0.0, 0.0 }, 0.8, 0.05));
    host.findWoodById(log).?.surface_heat = 2.0;

    games.host_phys.player.position = vec(5.0 + _f32(left_fire_radius_m) + 1.0, 6.0, 13.0);
    host.others_m[0] = .{ 7.0, 6.0, 12.0 };
    host.other_count = 1;
    for (0..300) |_| {
        host.stepFireElements(&games.world, &games.host_phys, 0.2);
    }
    try expect(host.activeFireElementCount() > 0);
    host.other_count = 0;
    for (0..300) |_| {
        host.stepFireElements(&games.world, &games.host_phys, 0.2);
    }
    try expectEqual(@as(usize, 0), host.activeFireElementCount());
}

test "what a guest lays down has one number in both games, and is there once" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const guest: *BackcountryState = &games.guest;
    const host: *BackcountryState = &games.host;
    const item_reg: *const items.ItemRegistry = &games.item_reg;
    const flat: Quat = physics.quat_identity;
    const still: [3]f32 = @splat(0.0);
    const wood_at: [3]f64 = .{ 6.0, 6.0, 11.1 };
    const food_at: [3]f64 = .{ 8.0, 6.0, 11.2 };
    const none: [2]i32 = .{ 0, 0 };
    const wood_id: u32 =
        try guest.spawnFirewood(&games.guest_phys, item_reg, .branch, wood_at, flat, still, 0.0, none, 255);
    const cook_id: u32 = try guest.spawnCookingFood(&games.guest_phys, item_reg, .rabbit, food_at, flat, still, 0.0);

    // Heard twice, it is there once all the same.
    for (0..2) |_| {
        const host_phys: *physics.VoxelPhysicsWorld = &games.host_phys;
        try expect(
            try host.spawnFirewoodAs(wood_id, host_phys, item_reg, .branch, wood_at, flat, still, 0.0, none, 255),
        );
        try host.spawnCookingFoodAs(cook_id, host_phys, item_reg, .rabbit, food_at, flat, still, 0.0);
    }
    const foods_body: u32 = guest.cooking_bodies.items[0].phys_entity_id;
    const hosts_own: u32 = try games.layDown(.twig, 4.0, 6.0);
    try expect(hosts_own < TwoGames.guests_first and wood_id >= TwoGames.guests_first);
    try games.tell();
    try games.tell();
    try expectEqual(@as(usize, 3), games.host_phys.dynamic_bodies.items.len);
    try expectEqual(@as(usize, 3), games.guest_phys.dynamic_bodies.items.len);
    try expect(guest.findWoodByIdConst(wood_id) != null and guest.findWoodByIdConst(hosts_own) != null);
    try expectEqual(foods_body, guest.cooking_bodies.items[0].phys_entity_id);

    // The host eats the food.
    host.takeOut(&games.host_phys, .{ .food = cook_id }, 0.0);
    try games.tell();
    try expectEqual(@as(usize, 0), guest.cooking_bodies.items.len);
    try expectEqual(@as(usize, 2), games.guest_phys.dynamic_bodies.items.len);
}

test "a trap near any of the players waits, and a guest leaves all traps to the host" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const grass: voxel.Block = .fromType(games.block_reg.built_ins.grass);
    try games.world.setBlocks(&games.vfs, .{ .low = .{ 24, 18, 32 }, .high = .{ 26, 20, 32 } }, grass);
    const now: f64 = worldTimeSec(games.world.world_time_ticks);
    const states = [_]*BackcountryState{ &games.host, &games.guest };
    const bodies = [_]*physics.VoxelPhysicsWorld{ &games.host_phys, &games.guest_phys };
    for (states, bodies) |bc, phys_world| {
        try expect(bc.placeRabbitSnare(&games.world, .{ 25, 19, 32 }, .{ 0, 0, 1 }, 0.5, now, 0));
        bc.traps.items[0].next_eval_time_sec = now;
        phys_world.player.position = vec(200.0, 6.0, 13.0);
        bc.others_m[0] = .{ 9.0, 6.0, 12.0 };
        bc.other_count = 1;
        for (0..130) |_| {
            bc.step(&games.world, phys_world, &games.item_reg, null, 0, false, 1.0 / 60.0);
        }
    }
    try expectEqual(now + 45.0, games.host.traps.items[0].next_eval_time_sec);
    try expectEqual(now, games.guest.traps.items[0].next_eval_time_sec);
}

test "dropping a branch at max_live_firewood displaces distant deadfall and stays immediately visible" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = undefined;
    var vfs: world_sim.VirtualFs = undefined;
    try buildFlatStoneTestWorld(testing_allocator, &block_reg, &item_reg, &world, &vfs);
    defer world.deinit();
    defer vfs.deinit();
    var phys_world: physics.VoxelPhysicsWorld = try .init(testing_allocator, &world, .{ 4.0, 4.0, 13.0 });
    defer phys_world.deinit();
    var bc: BackcountryState = .init(testing_allocator, 4242);
    defer bc.deinit();

    const flat: Quat = physics.quat_identity;
    const still: [3]f32 = @splat(0.0);
    // Fill all max_live_firewood slots with scattered deadfall far from the player (20..115 m away).
    var farthest_id: u32 = 0;
    for (0..max_live_firewood) |idx| {
        const dist_m: f64 = 20.0 + _f64(idx);
        const wid: u32 = try bc.spawnFirewood(
            &phys_world,
            &item_reg,
            .branch,
            .{ 4.0 + dist_m, 4.0, 11.2 },
            flat,
            still,
            0.05,
            .{ @intCast(idx), 0 },
            @intCast(idx % 64),
        );
        farthest_id = wid;
    }
    try expectEqual(max_live_firewood, bc.liveFirewoodCount());

    // Now the player drops a branch right in front of them: it must spawn live and visible right away!
    const dropped_pos: [3]f64 = .{ 5.0, 4.0, 11.4 };
    const dropped_id: u32 = try bc.spawnFirewood(
        &phys_world,
        &item_reg,
        .branch,
        dropped_pos,
        flat,
        still,
        0.04,
        .{ 0, 0 },
        255,
    );
    const dropped: FirewoodRecord = bc.findWoodByIdConst(dropped_id).?.*;
    try expect(!dropped.dormant);
    try expect(dropped.phys_entity_id != 0);
    try expectEqual(max_live_firewood, bc.liveFirewoodCount());
    // The farthest scattered deadfall stick was dehydrated to make room.
    try expect(bc.findWoodByIdConst(farthest_id).?.dormant);

    // Confirm the dropped branch is emitted into the live render box buffer immediately.
    var boxes: [max_live_firewood + 8]entities_fx.OrientedBoxInstance = undefined;
    var box_count: usize = 0;
    bc.emitTier1Boxes(&phys_world, &boxes, &box_count);
    const dropped_local: Vec = phys_world.worldToLocal(dropped_pos);
    var found_dropped_box: bool = false;
    for (boxes[0..box_count]) |box| {
        const dx: f32 = box.center_pad[0] - dropped_local[0];
        const dy: f32 = box.center_pad[1] - dropped_local[1];
        const dz: f32 = box.center_pad[2] - dropped_local[2];
        if (dx * dx + dy * dy + dz * dz < 0.01) {
            found_dropped_box = true;
            break;
        }
    }
    try expect(found_dropped_box);
}

test "remote guest trail flag placement and recolor survive host sync via ensureLoadedBox" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();

    const trunk_pos: [3]i32 = .{ 300, 12, 42 };
    const trunk_block: voxel.Block = .fromType(games.block_reg.built_ins.spruce_log);
    // Plant a spruce trunk in a distant chunk, save it, then evict it on host so host has it unloaded.
    try games.world.setBlock(&games.vfs, trunk_pos[0], trunk_pos[1], trunk_pos[2], trunk_block);
    const far_cpos: voxel.ChunkPosition = .fromWorldPos(trunk_pos, .lod_1);
    try expect(try games.world.evictChunk(&games.vfs, far_cpos));
    try expect(!games.world.isKnown(trunk_pos));

    // Host loads the target box on demand before applying the guest's `.place_flag` action.
    try games.world.ensureLoadedBox(&games.vfs, .{
        .low = .{ trunk_pos[0] - 2, trunk_pos[1] - 2, trunk_pos[2] },
        .high = .{ trunk_pos[0] + 2, trunk_pos[1] + 2, trunk_pos[2] },
    });
    games.host.active_flag_color = .orange;
    try expectEqual(PlaceFlagOutcome.placed, games.host.placeTrailFlag(&games.world, trunk_pos, .{ 1, 0, 0 }, 1));
    try expectEqual(@as(usize, 1), games.host.trail_flags.items.len);

    // Guest re-colors the existing flag to blue (returns `.recolored`, still 1 flag total).
    games.host.active_flag_color = .blue;
    try expectEqual(PlaceFlagOutcome.recolored, games.host.placeTrailFlag(&games.world, trunk_pos, .{ 1, 0, 0 }, 1));
    try expectEqual(@as(usize, 1), games.host.trail_flags.items.len);
    try expectEqual(FlagColor.blue, games.host.trail_flags.items[0].color);

    // Sync host camp -> guest: guest converges to the exact 1 blue flag without wiping.
    try games.tell();
    try expectEqual(@as(usize, 1), games.guest.trail_flags.items.len);
    try expectEqual(FlagColor.blue, games.guest.trail_flags.items[0].color);
}

test "remote guest settle_wood preserves shelter on unloaded host chunks and altitude weather does not flicker" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();

    const far_pos: [3]f64 = .{ 400.0, 20.0, 12.0 };
    const settled_pos: [3]f64 = .{ 400.4, 20.1, 10.6 };
    const flat: Quat = physics.quat_identity;
    const still: [3]f32 = @splat(0.0);

    try expect(try games.host.spawnFirewoodAs(
        TwoGames.guests_first,
        &games.host_phys,
        &games.item_reg,
        .twig,
        far_pos,
        flat,
        still,
        0.04,
        .{ 0, 0 },
        255,
    ));
    // Verify that host has NOT loaded the distant chunk where the guest's campfire sits.
    try expect(!games.world.isKnown(voxel.blockAt(settled_pos)));

    // Guest settles the twig under a roof (`shelter = 0.85`) and lights it.
    try expect(games.host.applySettledWood(&games.host_phys, TwoGames.guests_first, settled_pos, flat, 0.85));
    const wood: *FirewoodRecord = games.host.findWoodById(TwoGames.guests_first).?;
    try expectEqual(settled_pos, wood.world_pos);
    try expectEqual(@as(f32, 0.85), wood.shelter_factor);

    // Stepping host fire elements over unloaded chunks must preserve the guest-reported shelter!
    try expect(games.host.trySeedFireElement(TwoGames.guests_first, .{ 0.0, 0.0, 0.0 }, 0.8, 0.05));
    games.host.others_m[0] = settled_pos;
    games.host.other_count = 1;
    games.host.stepFireElements(&games.world, &games.host_phys, 0.2);
    try expectEqual(@as(f32, 0.85), games.host.findWoodById(TwoGames.guests_first).?.shelter_factor);

    // Host stands in valley rain (`z = 12 m`); guest stands high in alpine snow (`z = 72 m`).
    games.host.weather.kind = .mountain_rain;
    games.host.weather.target_kind = .mountain_rain;
    games.host.weather.transition_t = 1.0;
    games.host.rain_intensity = WeatherKind.mountain_rain.precipTarget();
    games.host.weather.snow_intensity = 0.0;
    games.guest_phys.player.position = vec(4.0, 4.0, 72.0);
    try games.tell();
    try expectEqual(@as(f32, 0.0), games.guest.rain_intensity);
    try expect(@abs(games.guest.weather.snow_intensity - WeatherKind.mountain_rain.precipTarget()) < 0.001);
}

test "backcountry: on a round trunk a flag's band is a ring, its tails outside the bark; far off it is square" {
    var games: TwoGames = undefined;
    try games.begin();
    defer games.end();
    const bc: *BackcountryState = &games.host;
    const player: *const physics.VoxelPhysicsWorld = &games.host_phys;
    const feet: [3]f64 = player.worldPositionF64();
    const feet_block: [3]i32 = .{
        @floor(feet[0] * _f64(voxel.blocks_per_m)),
        @floor(feet[1] * _f64(voxel.blocks_per_m)),
        @floor(feet[2] * _f64(voxel.blocks_per_m)),
    };
    const near: [3]i32 = .{ feet_block[0] + 6, feet_block[1], feet_block[2] + 3 };
    for ([_]i32{ 1, 2 }) |wide| {
        for ([_]voxel.Neighbor{ .pos_x, .neg_x, .pos_y, .neg_y }) |face| {
            bc.trail_flags.clearRetainingCapacity();
            const high: [3]i32 = .{ near[0] + wide - 1, near[1] + wide - 1, near[2] };
            const flag: TrailFlag = .{ .id = 7, .trunk = .{ .low = near, .high = high }, .face = face, .color = .red };
            try bc.trail_flags.append(bc.allocator, flag);
            const middle: Vec = player.worldToLocal(flag.trunk.middle());
            const shaft_m: f32 = if (wide == 1) 0.246 else 0.492;
            const packed_trunk = [_]Vec{
                .{ middle[0], middle[1], middle[2] - 1.2, shaft_m },
                .{ 0.068, 6.0, 0.0, 0.92 },
            };
            const trunk: trunk_shape.Trunk = .fromPacked(packed_trunk[0], packed_trunk[1]);
            const eye: [2]f32 = .{ middle[0] - 2.0, middle[1] };
            var bands: [4]Vec = undefined;
            var boxes: [4]entities_fx.OrientedBoxInstance = undefined;
            for (0..40) |moment| {
                bc.sim_time_sec = 0.23 * _f32(moment);
                var box_count: usize = 0;
                const near_by: trunk_shape.RoundTrunks = .{ .trunks = &packed_trunk, .eye = eye, .whole_within_m = 44 };
                const band_count: usize = bc.emitTrailFlags(player, near_by, &bands, &boxes, &box_count);
                try expectEqual(@as(usize, 1), band_count);
                try expectEqual(@as(usize, 2), box_count);
                for (boxes[0..box_count]) |box| {
                    for (0..4) |corner| {
                        const across: f32 = if (corner % 2 == 0) box.half_pad[0] else -box.half_pad[0];
                        const along: f32 = if (corner / 2 == 0) box.half_pad[2] else -box.half_pad[2];
                        const inner: Vec = rotate(box.quat, .{ across, -box.half_pad[1], along, 0 });
                        const x: f32 = box.center_pad[0] + inner[0] - middle[0];
                        const y: f32 = box.center_pad[1] + inner[1] - middle[1];
                        const height: f32 = box.center_pad[2] + inner[2] - trunk.bottom_z;
                        const bark_m: f32 = trunk.edgeRadius(atan2Rad(y, x), height, 0.0);
                        // `edgeRadius` is the most the bark reaches out between two edges.
                        try expect(sqrt(x * x + y * y) > bark_m);
                    }
                }
            }
            // The bark has begun to shrink into the cubes: a box again, and no ring.
            var far_count: usize = 0;
            const far: trunk_shape.RoundTrunks = .{ .trunks = &packed_trunk, .eye = eye, .whole_within_m = 1.5 };
            try expectEqual(@as(usize, 0), bc.emitTrailFlags(player, far, &bands, &boxes, &far_count));
            try expectEqual(@as(usize, 3), far_count);
        }
    }
}
