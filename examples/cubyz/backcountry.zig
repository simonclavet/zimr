//! Outfirst Trails Backcountry Simulation (`examples/cubyz/backcountry.zig`)
//!
//! Pure-Zig, zero-global wilderness survival, firecraft, cooking, wayfinding, and vitals engine
//! layered cleanly on top of Cubyz's voxel world and `zimrphysics`.
//!
//! What lives in this module:
//!   - **Physics-Driven Freeform Firewood & Emergent `FireElement`s:** Twigs, medium branches, and
//!     thick logs exist as real `zimrphysics` rigid bodies (with collider half-extents >= 0.046 m
//!     to avoid `penetration_slop` sinking, and explicit wake-before-`removeBody` on burnout so
//!     upper logs physically tumble into the embers). Matches ignite the exact body-local raycast
//!     hit point; flames multiply along branches and jump upward via convection onto larger logs.
//!   - **Stasis Dehydration & Forest-Floor Deadfall Scatter:** Distant firewood (> 96 m) dehydrates
//!     out of `zimrphysics` into lightweight dormant records and rehydrates seamlessly within 72 m.
//!     Per-chunk deterministic scatter (`GatheredScatterMask`) organically depletes local kindling.
//!   - **Physical Radiant Cooking:** Dropped or held wild rabbit & brook trout cook smoothly from
//!     raw -> sizzling -> golden cooked -> charred beside active `FireElement`s with zero UI menus.
//!   - **No-Map Wayfinding:** 4-color wind-fluttering tree trail flags, 1..5 stacked alpine stone
//!     cairns, and a spring-damped 3D handheld Brass Compass tracking magnetic North (+Y).
//!   - **20-Minute Asymmetric Day/Night Clock & Two Invisible Meters:** 15 min day / 5 min night on
//!     `world_time_ticks % 24000`, quiet on-screen text cues for Hunger and 2-minute Night Cold
//!     with 4-step voxel line-of-sight campfire warmth (zero HUD bars, zero stamina/sleep).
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
const physics = @import("physics.zig");
const entities_fx = @import("entities_fx.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Quat = zm.Quat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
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
pub const max_bc_particles: usize = 384;

/// Distance hysteresis (meters) for moving firewood in and out of `zimrphysics`.
pub const stasis_dehydrate_radius_m: f64 = 96.0;
pub const stasis_rehydrate_radius_m: f64 = 72.0;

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

/// One cloth trail flag tied around a tree trunk side face (`oak_log`, `spruce_log`, `birch_log`).
pub const TrailFlag = struct {
    id: u32,
    trunk_block: [3]i32,
    face: voxel.Neighbor,
    color: FlagColor,
    placed_day: u16 = 0,
    owner_peer_id: u32 = 0,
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
/// into our asymmetric 15-minute day / 5-minute night cycle while keeping `/time set <ticks>` intact.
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

/// Quiet diegetic status cues replacing HUD progress bars (D5).
pub const SurvivalCue = enum(u8) {
    none = 0,
    hungry = 1,
    very_hungry = 2,
    starving = 3,
    getting_cold = 4,
    freezing = 5,
    warming_up = 6,

    pub fn message(self: SurvivalCue) []const u8 {
        return switch (self) {
            .none => "",
            .hungry => "You are hungry.",
            .very_hungry => "You are very hungry.",
            .starving => "You are starving.",
            .getting_cold => "You are getting cold.",
            .freezing => "You are freezing -- get close to a fire.",
            .warming_up => "Warming up by the fire.",
        };
    }
};

/// Cause shown on the quiet death summary overlay before waking at the last camp.
pub const DeathCause = enum(u8) {
    none = 0,
    starvation = 1,
    hypothermia = 2,

    pub fn headline(self: DeathCause) []const u8 {
        return switch (self) {
            .none => "",
            .starvation => "You starved in the backcountry.",
            .hypothermia => "You froze in the night.",
        };
    }
};

/// Two invisible survival meters (Hunger + 2-minute Night Cold) with zero HUD progress bars.
pub const PlayerVitals = struct {
    hunger: f32 = 0.0, // 0.0 full .. 1.0 dead
    cold: f32 = 0.0, // 0.0 warm .. 1.0 frozen dead
    wetness: f32 = 0.0, // 0.0 dry .. 1.0 soaked
    fire_warmth: f32 = 0.0, // 0.0..1.0 smoothed line-of-sight campfire warmth
    dead: bool = false,
    death_cause: DeathCause = .none,
    days_survived: u32 = 0,
    distance_hiked_m: f64 = 0.0,
    last_camp_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    last_player_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    has_prev_pos: bool = false,
    cue: SurvivalCue = .none,
    frost_rim: f32 = 0.0,
    hunger_desat: f32 = 0.0,
    breath_timer: f32 = 0.0,
    warmth_query_timer: f32 = 0.0,
    raw_fire_warmth: f32 = 0.0,
    sheltered_overhead: bool = false,

    /// Eat a food item, reducing hunger cleanly without dropping below 0.0.
    pub fn eatFood(self: *PlayerVitals, hunger_relief: f32) void {
        self.hunger = @max(0.0, self.hunger - hunger_relief);
    }

    /// Clear fatal vitals upon waking at the last campfire or trailhead (world stays 100% intact).
    pub fn respawnAtCamp(self: *PlayerVitals) void {
        self.hunger = 0.18;
        self.cold = 0.0;
        self.wetness = 0.0;
        self.fire_warmth = 0.0;
        self.dead = false;
        self.death_cause = .none;
        self.cue = .none;
        self.frost_rim = 0.0;
        self.hunger_desat = 0.0;
    }

    /// Resolve the single quiet lower-center survival text cue, letting immediate hypothermia
    /// override mild hunger so the hiker always sees the most urgent signal.
    pub fn resolveCue(self: *const PlayerVitals) SurvivalCue {
        if (self.dead) {
            return .none;
        }
        if (self.cold >= 0.72) {
            return if (self.fire_warmth > 0.25) .warming_up else .freezing;
        }
        if (self.hunger >= 0.90) {
            return .starving;
        }
        if (self.cold >= 0.45) {
            return if (self.fire_warmth > 0.25) .warming_up else .getting_cold;
        }
        if (self.hunger >= 0.75) {
            return .very_hungry;
        }
        if (self.hunger >= 0.55) {
            return .hungry;
        }
        return .none;
    }
};

/// Lightweight particle pool for HDR sparks, moisture/cooking steam, towering smoke, and breath.
pub const BackcountryParticleKind = enum(u8) {
    spark = 0,
    steam = 1,
    smoke = 2,
    breath = 3,
};

pub const BackcountryParticle = struct {
    kind: BackcountryParticleKind,
    world_pos: [3]f64,
    vel: [3]f32,
    age: f32 = 0.0,
    max_age: f32 = 1.0,
    size: f32 = 0.04,
};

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
    too_hot_to_pickup,
    inventory_full,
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
    const bb: voxel.BuiltInBlocks = blocks.built_ins;
    return block_type == bb.oak_log or
        block_type == bb.spruce_log or
        block_type == bb.birch_log or
        block_type == bb.oak_fence;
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

/// Check 10 voxels straight up (`+Z`) from `world_pos` to detect rocky cliff overhangs or spruce
/// canopies that shield campfires (and hikers!) from rain and Alpine wind.
pub fn computeOverheadShelter(world: *const world_sim.ServerWorld, world_pos: [3]f64) f32 {
    const wx: i32 = @floor(world_pos[0]);
    const wy: i32 = @floor(world_pos[1]);
    const base_z: i32 = @floor(world_pos[2]);
    var dz: i32 = 1;
    while (dz <= 10) : (dz += 1) {
        const blk: voxel.Block = world.getLoadedBlock(wx, wy, base_z + dz) orelse continue;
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

/// Cheap 4-step voxel line-of-sight ray from campfire element to player chest so a fire tucked
/// behind a solid stone cliff does not warm you through rock.
pub fn hasFireLineOfSight(
    world: *const world_sim.ServerWorld,
    from_world: [3]f64,
    to_world: [3]f64,
) bool {
    const steps: usize = 4;
    var step_i: usize = 1;
    while (step_i <= steps) : (step_i += 1) {
        const t: f64 = _f64(step_i) / _f64(steps + 1);
        const sx: i32 = @floor(from_world[0] + (to_world[0] - from_world[0]) * t);
        const sy: i32 = @floor(from_world[1] + (to_world[1] - from_world[1]) * t);
        const sz: i32 = @floor(from_world[2] + (to_world[2] - from_world[2]) * t);
        const blk: voxel.Block = world.getLoadedBlock(sx, sy, sz) orelse continue;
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
    particles: ArrayList(BackcountryParticle) = .empty,
    gathered_scatter: std.hash_map.Auto([2]i32, u64) = .empty,
    populated_scatter_chunks: std.hash_map.Auto([2]i32, void) = .empty,

    vitals: PlayerVitals = .{},
    compass: CompassNeedleState = .{},
    active_flag_color: FlagColor = .orange,
    drop_lengthwise: bool = false,
    match_flare_timer: f32 = 0.0,
    bow_drill_progress: f32 = 0.0,
    bow_drill_target_wood_id: u32 = 0,
    held_cook_progress: f32 = 0.0,
    held_cook_item_id: items.ItemId = 0,

    // Environmental hooks (driven by Milestone B4 WeatherSystem; calm defaults in B2/B3).
    rain_intensity: f32 = 0.0,
    wind_dir_xy: [2]f32 = .{ 0.85, 0.52 },
    wind_speed: f32 = 0.35,

    next_wood_id: u32 = 1,
    next_cook_id: u32 = 1,
    next_flag_id: u32 = 1,
    next_cairn_id: u32 = 1,

    fire_step_accum: f32 = 0.0,
    stasis_accum: f32 = 0.0,
    smoke_accum: f32 = 0.0,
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
        self.particles.clearRetainingCapacity();
        self.gathered_scatter.clearRetainingCapacity();
        self.populated_scatter_chunks.clearRetainingCapacity();
        self.vitals = .{
            .last_camp_pos = spawn_pos,
            .last_player_pos = spawn_pos,
            .has_prev_pos = true,
        };
        self.compass = .{};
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
        self.fire_step_accum = 0.0;
        self.stasis_accum = 0.0;
        self.smoke_accum = 0.0;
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
        if (self.firewoods.items.len >= max_dormant_firewood) {
            // Recycle the oldest dormant unlit stick if the global cap is full.
            var evict_idx: ?usize = null;
            for (self.firewoods.items, 0..) |w, idx| {
                if (w.dormant and !self.isWoodTooHotToPickup(w.wood_id)) {
                    evict_idx = idx;
                    break;
                }
            }
            if (evict_idx) |idx| {
                _ = self.firewoods.swapRemove(idx);
            } else {
                return 0;
            }
        }

        const can_spawn_live: bool = self.liveFirewoodCount() < max_live_firewood;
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

        const wood_id: u32 = self.next_wood_id;
        self.next_wood_id += 1;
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
        return wood_id;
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
        if (self.cooking_bodies.items.len >= max_cooking_bodies) {
            const oldest: CookingRecord = self.cooking_bodies.orderedRemove(0);
            _ = phys_world.removeDynamicBodyById(oldest.phys_entity_id);
        }
        const bi: items.BuiltInItems = item_registry.built_ins;
        const item_id: items.ItemId = if (kind == .rabbit) bi.raw_rabbit else bi.raw_trout;
        const phys_id: u32 = try phys_world.spawnCookingFoodBody(world_pos, rot, lin_vel, item_id);
        const cook_id: u32 = self.next_cook_id;
        self.next_cook_id += 1;
        try self.cooking_bodies.append(self.allocator, .{
            .cook_id = cook_id,
            .phys_entity_id = phys_id,
            .kind = kind,
            .world_pos = world_pos,
            .rot = rot,
            .cook_progress = clamp(initial_progress, 0.0, 2.0),
        });
        return cook_id;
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
    fn trySeedFireElement(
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
        const wood_idx: usize = self.findWoodIndexByPhysId(hit.entity_id) orelse return .no_wood_record;
        const pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(hit.entity_id) orelse
            return .no_wood_record;
        const wood: *FirewoodRecord = &self.firewoods.items[wood_idx];

        // Exact transform into host branch body-local coordinates, clamped snugly onto bark surface.
        const rel_local: Vec = hit.point_local - pose.local_pos;
        const body_local: Vec = rotate(qconj(pose.rot), rel_local);
        const vis_half: [3]f32 = wood.size.visualHalfExtents();
        const clamped_local: [3]f32 = .{
            clamp(body_local[0], -(vis_half[0] - 0.03), vis_half[0] - 0.03),
            clamp(body_local[1], -vis_half[1], vis_half[1]),
            clamp(body_local[2], -vis_half[2], vis_half[2]),
        };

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
            _ = self.trySeedFireElement(wood.wood_id, clamped_local, initial_intensity, 0.08);
            // Refresh last camp respawn coordinate whenever the hiker lights a real fire!
            self.vitals.last_camp_pos = .{ hit_world[0], hit_world[1], hit_world[2] + 1.5 };
            return .ignited;
        }

        // Not enough heat yet (too thick or rain-soaked): emit brief sizzle steam & dying ember.
        _ = self.trySeedFireElement(wood.wood_id, clamped_local, 0.14, 0.08);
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

    /// Deterministically populate forest-floor deadfall twigs, fallen branches, thick logs, and
    /// streamside river stones for one LOD-0 chunk column, honoring `GatheredScatterMask`.
    pub fn populateChunkScatter(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        chunk_x: i32,
        chunk_y: i32,
    ) void {
        const key: [2]i32 = .{ chunk_x, chunk_y };
        if (self.populated_scatter_chunks.contains(key)) {
            return;
        }
        self.populated_scatter_chunks.put(self.allocator, key, {}) catch return;

        const gathered_mask: u64 = self.gathered_scatter.get(key) orelse 0;
        const bb: voxel.BuiltInBlocks = world.block_registry.built_ins;
        const chunk_seed: u64 = hashU64(
            self.world_seed ^
                (@as(u64, @bitCast(@as(i64, chunk_x))) *% 0x9E37_79B1) ^
                (@as(u64, @bitCast(@as(i64, chunk_y))) *% 0x85EB_CA77),
        );

        // 8 candidate natural forest-floor sites per 32x32 chunk (twigs, branches, rare thick logs).
        const site_count: usize = 8;
        var site_idx: usize = 0;
        while (site_idx < site_count) : (site_idx += 1) {
            const bit_mask: u64 = @as(u64, 1) << @intCast(site_idx);
            if ((gathered_mask & bit_mask) != 0) {
                continue;
            }
            const h0: u64 = hashU64(chunk_seed +% @as(u64, site_idx) *% 0x4CF5_AD43);
            const lx: i32 = @intCast(h0 & 31);
            const ly: i32 = @intCast((h0 >> 8) & 31);
            const wx: i32 = chunk_x * voxel.chunk_size + lx;
            const wy: i32 = chunk_y * voxel.chunk_size + ly;
            const col: terrain.ColumnSample = world.terrain_generator.sampleColumn(wx, wy);
            if (col.biome.kind == .ocean or col.surface_height <= world.terrain_generator.sea_level_z) {
                continue;
            }
            // Only scatter in loaded LOD-0 terrain where surface block is dry ground.
            const surface_blk: voxel.Block = world.getLoadedBlock(wx, wy, col.surface_height) orelse continue;
            const above_blk: voxel.Block = world.getLoadedBlock(wx, wy, col.surface_height + 1) orelse continue;
            if (!above_blk.isAir()) {
                continue;
            }
            const is_forest_floor: bool = surface_blk.typ == bb.grass or
                surface_blk.typ == bb.dirt or
                surface_blk.typ == bb.snow;
            const is_creek_edge: bool = surface_blk.typ == bb.river_pebbles or surface_blk.typ == bb.sand;

            const yaw: f32 = hashUnitF32(h0 ^ 0xA1B2) * 2.0 * pi;
            const rot: Quat = quatFromAxisAngle(vec(0.0, 0.0, 1.0), yaw);
            const spawn_pos: [3]f64 = .{
                _f64(wx) + 0.5,
                _f64(wy) + 0.5,
                _f64(col.surface_height + 1) + 0.12,
            };

            if (is_forest_floor) {
                const roll: u32 = @truncate((h0 >> 16) % 100);
                // Dense forest/taiga spawns abundant kindling twigs + occasional thick fallen logs.
                const has_trees: bool = col.biome.kind == .forest or col.biome.kind == .snow_tundra or
                    col.biome.kind == .plains;
                if (!has_trees and roll >= 25) {
                    continue;
                }
                const size: FirewoodSize = if (roll < 56)
                    .twig
                else if (roll < 86)
                    .branch
                else
                    .log;
                _ = self.spawnFirewood(
                    phys_world,
                    item_registry,
                    size,
                    spawn_pos,
                    rot,
                    .{ 0.0, 0.0, 0.0 },
                    0.06,
                    key,
                    @intCast(site_idx),
                ) catch break;
            } else if (is_creek_edge and site_idx < 3) {
                // Scatter smooth river stones right along mountain streams for hearth rings & cairns.
                _ = phys_world.spawnHearthStoneBody(
                    spawn_pos,
                    rot,
                    .{ 0.0, 0.0, 0.0 },
                    item_registry.built_ins.river_stone,
                ) catch break;
            }
        }
    }

    /// 5 Hz emergent fire simulation (`dt = 0.20 s`):
    ///   - Cooperative cluster heat (`0.48 m`)
    ///   - 10-voxel overhead shelter & rain damping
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
                wood.shelter_factor = computeOverheadShelter(world, wood.world_pos);
            }
            const exposed_rain: f32 = self.rain_intensity * (1.0 - wood.shelter_factor);
            if (exposed_rain > 0.01) {
                wood.moisture = clamp01(wood.moisture + exposed_rain * 0.06 * dt);
            } else {
                wood.moisture = @max(0.0, wood.moisture - 0.004 * dt);
            }
        }

        // 3. Step every active cellular FireElement (intensity, drying, fuel burn, axial creep, convection).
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

            // Dormant distant fires decay slowly so abandoned camps eventually burn down to coals.
            const exposed_rain: f32 = self.rain_intensity * (1.0 - wood.shelter_factor);
            const effective_threshold: f32 = wood.size.ignitionThreshold() * (1.0 + 2.0 * wood.moisture);
            const sustained: bool = wood.surface_heat >= effective_threshold * 0.72 or
                elem.intensity > 0.25 or
                cluster_heat > 0.35;

            if (wood.dormant) {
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
            if (!wood.dormant and elem.intensity > 0.42 and elem.spread_timer <= 0.0) {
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
            if (!wood.dormant) {
                const elem_local_v: Vec = phys_world.worldToLocal(wp);
                for (self.firewoods.items) |*neighbor| {
                    if (neighbor.wood_id == wood.wood_id or neighbor.dormant) {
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

        // 4. Burnout & physical pile collapse!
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
                if (other.wood_id == wood.wood_id or other.dormant) {
                    continue;
                }
                const dx: f64 = other.world_pos[0] - wood.world_pos[0];
                const dy: f64 = other.world_pos[1] - wood.world_pos[1];
                const dz: f64 = other.world_pos[2] - wood.world_pos[2];
                if (dx * dx + dy * dy + dz * dz < 1.1 * 1.1) {
                    other.surface_heat = @min(2.6, other.surface_heat + 0.35);
                }
            }

            // CRITICAL `zimrphysics` INVARIANT: wake all nearby sleeping bodies BEFORE removing
            // the burned-out body so stacked logs above immediately collapse into the hot embers!
            if (!wood.dormant and wood.phys_entity_id != 0) {
                const local_center: Vec = phys_world.worldToLocal(wood.world_pos);
                phys_world.wakeDynamicBodiesNear(local_center, 1.50);
                _ = phys_world.removeDynamicBodyById(wood.phys_entity_id);
            }
            _ = self.firewoods.swapRemove(wood_idx);
            self.burnout_events_total += 1;
        }
    }

    /// Synchronize live firewood transforms from `zimrphysics`, dehydrate sticks beyond `96 m`,
    /// and rehydrate dormant camp wood within `72 m` (up to `max_live_firewood`).
    pub fn syncFirewoodStasis(
        self: *BackcountryState,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        player_world_pos: [3]f64,
        run_hysteresis: bool,
    ) void {
        const dehydrate_sq: f64 = stasis_dehydrate_radius_m * stasis_dehydrate_radius_m;
        const rehydrate_sq: f64 = stasis_rehydrate_radius_m * stasis_rehydrate_radius_m;
        var live_count: usize = 0;

        // First sync live transforms & dehydrate anything past 96 m.
        for (self.firewoods.items) |*wood| {
            if (!wood.dormant and wood.phys_entity_id != 0) {
                if (phys_world.findDynamicBodyPose(wood.phys_entity_id)) |pose| {
                    wood.world_pos = pose.world_pos;
                    wood.rot = pose.rot;
                }
                const dx: f64 = wood.world_pos[0] - player_world_pos[0];
                const dy: f64 = wood.world_pos[1] - player_world_pos[1];
                const dist_sq: f64 = dx * dx + dy * dy;
                if (run_hysteresis and dist_sq > dehydrate_sq) {
                    _ = phys_world.removeDynamicBodyById(wood.phys_entity_id);
                    wood.phys_entity_id = 0;
                    wood.dormant = true;
                } else {
                    live_count += 1;
                }
            }
        }

        // Rehydrate dormant camp branches within 72 m when the hiker returns to an old camp.
        if (run_hysteresis and live_count < max_live_firewood) {
            for (self.firewoods.items) |*wood| {
                if (!wood.dormant or live_count >= max_live_firewood) {
                    continue;
                }
                const dx: f64 = wood.world_pos[0] - player_world_pos[0];
                const dy: f64 = wood.world_pos[1] - player_world_pos[1];
                if (dx * dx + dy * dy <= rehydrate_sq) {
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
                    } else |_| {}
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
            if (!hasFireLineOfSight(world, fwp, player_chest_world)) {
                continue;
            }
            const lin: f32 = clamp01(1.0 - dist / 4.8);
            warmth += elem.intensity * pow(lin, 1.6);
        }
        return clamp01(warmth);
    }

    /// Advance invisible Hunger and exact 2-minute Night Cold meters, plus cold breath puffs.
    pub fn stepVitals(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        clock: BackcountryClock,
        player_world_pos: [3]f64,
        in_water: bool,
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

        if (creative_mode or self.vitals.dead) {
            self.vitals.cue = self.vitals.resolveCue();
            return;
        }

        const chest_pos: [3]f64 = .{ player_world_pos[0], player_world_pos[1], player_world_pos[2] + 0.45 };
        self.vitals.warmth_query_timer -= dt;
        if (self.vitals.warmth_query_timer <= 0.0) {
            self.vitals.warmth_query_timer = 0.25; // 4 Hz LOS warmth + shelter query
            self.vitals.raw_fire_warmth = self.computeFireWarmthAt(world, phys_world, chest_pos);
            self.vitals.sheltered_overhead = computeOverheadShelter(world, chest_pos) >= 0.50;
        }
        const smooth_alpha: f32 = clamp01(dt * 4.5);
        self.vitals.fire_warmth += (self.vitals.raw_fire_warmth - self.vitals.fire_warmth) * smooth_alpha;

        // Wetness from swimming or exposed rain; dries briskly beside an active fire.
        if (in_water) {
            self.vitals.wetness = clamp01(self.vitals.wetness + 0.45 * dt);
        } else if (self.rain_intensity > 0.15 and !self.vitals.sheltered_overhead) {
            self.vitals.wetness = clamp01(self.vitals.wetness + 0.04 * self.rain_intensity * dt);
        } else if (self.vitals.fire_warmth > 0.15) {
            self.vitals.wetness = @max(0.0, self.vitals.wetness - 0.08 * self.vitals.fire_warmth * dt);
        } else {
            self.vitals.wetness = @max(0.0, self.vitals.wetness - 0.012 * dt);
        }

        // Hunger: 35 real minutes (2100 s) full -> starvation; 0.85x slower resting by night fire.
        const hunger_scale: f32 = if (clock.is_night and self.vitals.fire_warmth > 0.20) 0.85 else 1.0;
        self.vitals.hunger = clamp01(self.vitals.hunger + (1.0 / 2100.0) * hunger_scale * dt);

        // Night Cold: exact 120-second (2.0-minute) excursion window away from fire at night!
        if (self.vitals.fire_warmth > 0.15) {
            const warm_rate: f32 = 0.045 + 0.040 * self.vitals.fire_warmth;
            self.vitals.cold = @max(0.0, self.vitals.cold - warm_rate * dt);
        } else if (clock.is_night) {
            var chill_mult: f32 = 1.0 + self.vitals.wetness * 0.25;
            if (player_world_pos[2] > 75.0) {
                chill_mult += 0.15;
            }
            if (self.vitals.sheltered_overhead) {
                chill_mult = @max(0.55, chill_mult - 0.15);
            }
            self.vitals.cold = clamp01(self.vitals.cold + (1.0 / 120.0) * chill_mult * dt);
        } else {
            const high_alpine: bool = player_world_pos[2] > 90.0 or self.rain_intensity > 0.65;
            if (high_alpine) {
                self.vitals.cold = clamp01(self.vitals.cold + (1.0 / 420.0) * dt);
            } else {
                self.vitals.cold = @max(0.0, self.vitals.cold - 0.035 * dt);
            }
        }

        // Diegetic frost rim & starvation desaturation scalars (fed to `hdr_composite_fs` in B3).
        self.vitals.frost_rim = clamp01((self.vitals.cold - 0.50) / 0.45);
        self.vitals.hunger_desat = clamp01((self.vitals.hunger - 0.86) / 0.14);

        // Visible white breath puffs in cold night air every 2.4 s.
        if (clock.is_night or self.vitals.cold >= 0.35 or player_world_pos[2] > 85.0) {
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

        if (self.vitals.cold >= 1.0) {
            self.vitals.dead = true;
            self.vitals.death_cause = .hypothermia;
        } else if (self.vitals.hunger >= 1.0) {
            self.vitals.dead = true;
            self.vitals.death_cause = .starvation;
        }
        self.vitals.cue = self.vitals.resolveCue();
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

        // 2. Sync live firewood poses every frame; run 96m/72m stasis hysteresis at 1 Hz.
        const player_world_pos: [3]f64 = phys_world.worldPositionF64();
        self.stasis_accum += clamped_dt;
        const do_hysteresis: bool = self.stasis_accum >= 1.0;
        if (do_hysteresis) {
            self.stasis_accum = 0.0;
        }
        self.syncFirewoodStasis(phys_world, item_registry, player_world_pos, do_hysteresis);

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
        if (self.smoke_accum >= 0.22) {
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
                self.emitParticle(.{
                    .kind = .smoke,
                    .world_pos = wp,
                    .vel = .{
                        self.wind_dir_xy[0] * self.wind_speed * 0.9,
                        self.wind_dir_xy[1] * self.wind_speed * 0.9,
                        1.45 + @min(fl.intensity, 2.0) * 0.45,
                    },
                    .max_age = 9.5,
                    .size = 0.14 + @min(fl.intensity, 2.0) * 0.05,
                });
                if (self.nextRand01() < 0.55) {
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

        // 7. Invisible survival vitals (Hunger + 2-minute Night Cold).
        const clock: BackcountryClock = evaluateBackcountryClock(world.world_time_ticks);
        self.stepVitals(world, phys_world, clock, player_world_pos, phys_world.in_water, creative_mode, clamped_dt);
    }

    /// Tie a fluttering cloth trail flag onto a side face (`+X/-X/+Y/-Y`) of a tree trunk.
    pub fn placeTrailFlag(
        self: *BackcountryState,
        world: *const world_sim.ServerWorld,
        trunk_block: [3]i32,
        normal: [3]i32,
        day_number: u16,
    ) bool {
        if (self.trail_flags.items.len >= max_trail_flags) {
            return false;
        }
        const blk: voxel.Block = world.getLoadedBlock(trunk_block[0], trunk_block[1], trunk_block[2]) orelse
            return false;
        if (!isFlagHostBlock(world.block_registry, blk.typ)) {
            return false;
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
            return false;

        // Avoid duplicate flags on the same trunk face (allow re-coloring in place!).
        for (self.trail_flags.items) |*flag| {
            if (flag.trunk_block[0] == trunk_block[0] and
                flag.trunk_block[1] == trunk_block[1] and
                flag.trunk_block[2] == trunk_block[2] and
                flag.face == face)
            {
                flag.color = self.active_flag_color;
                return false;
            }
        }
        const id: u32 = self.next_flag_id;
        self.next_flag_id += 1;
        self.trail_flags.append(self.allocator, .{
            .id = id,
            .trunk_block = trunk_block,
            .face = face,
            .color = self.active_flag_color,
            .placed_day = day_number,
        }) catch return false;
        return true;
    }

    /// Remove and return count of any trail flags attached to a broken tree trunk block.
    pub fn removeFlagsOnBlock(self: *BackcountryState, trunk_block: [3]i32) u16 {
        var removed: u16 = 0;
        var idx: usize = 0;
        while (idx < self.trail_flags.items.len) {
            const flag: TrailFlag = self.trail_flags.items[idx];
            if (flag.trunk_block[0] == trunk_block[0] and
                flag.trunk_block[1] == trunk_block[1] and
                flag.trunk_block[2] == trunk_block[2])
            {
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
            const fx: f64 = _f64(flag.trunk_block[0]) + 0.5 + _f64(delta[0]) * 0.56;
            const fy: f64 = _f64(flag.trunk_block[1]) + 0.5 + _f64(delta[1]) * 0.56;
            const fz: f64 = _f64(flag.trunk_block[2]) + 0.45;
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

    /// Stack 1..5 tapered alpine stones on top of a solid ridge/ground block to build a cairn.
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
        for (self.stone_cairns.items) |*cairn| {
            if (cairn.base_block[0] == base_block[0] and
                cairn.base_block[1] == base_block[1] and
                cairn.base_block[2] == base_block[2])
            {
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

    /// Pick up targeted firewood, river stone, cooking food, trail flag, or forage a wild berry bush.
    pub fn interactWithTarget(
        self: *BackcountryState,
        world: *world_sim.ServerWorld,
        vfs: *world_sim.VirtualFs,
        phys_world: *physics.VoxelPhysicsWorld,
        item_registry: *const items.ItemRegistry,
        player_inventory: *items.Inventory,
        target_block: ?physics.BlockRayTarget,
        target_entity: ?physics.EntityRayHit,
        out_modified_block: *?[3]i32,
    ) InteractOutcome {
        const bi: items.BuiltInItems = item_registry.built_ins;
        out_modified_block.* = null;

        // 1. Dynamic physics entity pickup (firewood, cooking food, river stone) within 3.4 m.
        if (target_entity) |hit| {
            if (hit.distance <= 3.4) {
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
                        // Mark deterministic forest-floor scatter bit so local kindling depletes!
                        if (wood.scatter_bit < 64) {
                            const prev_mask: u64 = self.gathered_scatter.get(wood.scatter_chunk) orelse 0;
                            const next_mask: u64 = prev_mask | (@as(u64, 1) << @intCast(wood.scatter_bit));
                            self.gathered_scatter.put(self.allocator, wood.scatter_chunk, next_mask) catch |err| {
                                std.log.warn("cubyz backcountry scatter bit update failed: {s}", .{@errorName(err)});
                            };
                        }
                        const local_c: Vec = phys_world.worldToLocal(wood.world_pos);
                        phys_world.wakeDynamicBodiesNear(local_c, 1.2);
                        _ = phys_world.removeDynamicBodyById(wood.phys_entity_id);
                        _ = self.firewoods.swapRemove(w_idx);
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
                        _ = phys_world.removeDynamicBodyById(rec.phys_entity_id);
                        _ = self.cooking_bodies.swapRemove(c_idx);
                        return .{ .picked_up_item = .{ .item_id = item_id, .count = 1, .label = rec.displayName() } };
                    }
                } else if (hit.kind == .hearth_stone) {
                    if (player_inventory.insertStack(item_registry, .fromBaseItem(bi.river_stone, 1)) != 0) {
                        return .inventory_full;
                    }
                    _ = phys_world.removeDynamicBodyById(hit.entity_id);
                    return .{ .picked_up_item = .{ .item_id = bi.river_stone, .count = 1, .label = "River Stone" } };
                }
            }
        }

        // 2. Untie targeted tree trail flag within 3.8 m.
        if (self.pickTrailFlagNearRay(phys_world, 3.8)) |flag_idx| {
            if (player_inventory.insertStack(item_registry, .fromBaseItem(bi.trail_flag, 1)) != 0) {
                return .inventory_full;
            }
            _ = self.trail_flags.swapRemove(flag_idx);
            return .{ .picked_up_item = .{ .item_id = bi.trail_flag, .count = 1, .label = "Trail Flag" } };
        }

        // 3. Forage wild berry bush within 3.6 m.
        if (target_block) |tb| {
            if (tb.distance <= 3.6) {
                const blk: voxel.Block = world.getLoadedBlock(tb.hit_block[0], tb.hit_block[1], tb.hit_block[2]) orelse
                    voxel.Block.air;
                if (blk.typ == world.block_registry.built_ins.berry_bush) {
                    if (player_inventory.insertStack(item_registry, .fromBaseItem(bi.wild_berries, 2)) != 0) {
                        return .inventory_full;
                    }
                    world.setBlock(
                        vfs,
                        tb.hit_block[0],
                        tb.hit_block[1],
                        tb.hit_block[2],
                        voxel.Block.air,
                    ) catch |err| {
                        std.log.warn("cubyz backcountry berry bush clear failed: {s}", .{@errorName(err)});
                    };
                    out_modified_block.* = tb.hit_block;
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
            if (hit.distance <= 3.4) {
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
                            "[RMB] Tie {s} Trail Flag  ([R] Color)",
                            .{self.active_flag_color.label()},
                        ) catch "Tie Flag",
                        .has_e_action = false,
                    };
                }
                if (held_id == bi.river_stone and tb.normal[2] > 0) {
                    return .{ .text = "[RMB] Stack Stone Cairn / Drop Stone", .has_e_action = false };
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
                    .text = bufPrint(out_buf, "[RMB] Eat {s}", .{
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

    /// Tier 1 (Guaranteed): physical firewood (with live char darkening & glowing ember crusts),
    /// cooking food (raw -> golden -> charred), fluttering tree trail flags, and alpine stone cairns.
    pub fn emitTier1Boxes(
        self: *const BackcountryState,
        phys_world: *const physics.VoxelPhysicsWorld,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        const origin: [3]i32 = phys_world.floating_origin;
        const player_w: [3]f64 = phys_world.worldPositionF64();
        const bark_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.spruce_bark));
        const oak_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.oak_bark));
        const pebble_layer: f32 = _f32(@backingInt(meshing.BlockTextureLayer.river_pebbles));

        // 1. Live firewood rigid bodies (visual proportions + char darkening + glowing ember crust).
        for (self.firewoods.items) |wood| {
            if (wood.dormant or io_count.* >= out_boxes.len) {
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

        // 3. 4-color wind-fluttering Tree Trail Flags within 96 m (moonlit high-visibility markers!).
        const t: f32 = self.sim_time_sec;
        for (self.trail_flags.items) |flag| {
            if (io_count.* + 3 > out_boxes.len) {
                break;
            }
            const fwx: f64 = _f64(flag.trunk_block[0]) + 0.5;
            const fwy: f64 = _f64(flag.trunk_block[1]) + 0.5;
            const dx: f64 = fwx - player_w[0];
            const dy: f64 = fwy - player_w[1];
            if (dx * dx + dy * dy > 96.0 * 96.0) {
                continue;
            }
            const lx: f32 = _f32(flag.trunk_block[0] - origin[0]) + 0.5;
            const ly: f32 = _f32(flag.trunk_block[1] - origin[1]) + 0.5;
            const lz: f32 = _f32(flag.trunk_block[2] - origin[2]) + 0.56;
            const rgb: [3]f32 = flag.color.rgb();

            // Tight bark wrap band around the tree trunk.
            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                .{ lx, ly, lz },
                .{ 0.525, 0.525, 0.055 },
                0.0,
                0.0,
                rgb,
                -1.0,
                0.18,
            );
            io_count.* += 1;

            // Two fluttering ribbon tails hanging off the tied face normal.
            const delta: [3]i32 = flag.face.delta();
            const nx: f32 = _f32(delta[0]);
            const ny: f32 = _f32(delta[1]);
            const phase: f32 = _f32(flag.id % 64) * 0.41;
            const flutter_a: f32 = sinRad(t * (2.5 + 4.0 * self.wind_speed) + phase) * 0.34;
            const flutter_b: f32 = sinRad(t * (3.1 + 4.5 * self.wind_speed) + phase + 1.2) * 0.42;
            const face_yaw: f32 = if (delta[0] != 0) pi * 0.5 else 0.0;

            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                .{ lx + nx * 0.55 + ny * 0.04, ly + ny * 0.55 - nx * 0.04, lz - 0.19 },
                .{ 0.036, 0.010, 0.19 },
                face_yaw + flutter_a,
                flutter_a * 0.55,
                rgb,
                -1.0,
                0.22,
            );
            io_count.* += 1;

            out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitchEmissive(
                .{ lx + nx * 0.56 - ny * 0.05, ly + ny * 0.56 + nx * 0.05, lz - 0.14 },
                .{ 0.028, 0.009, 0.14 },
                face_yaw + flutter_b,
                flutter_b * 0.65,
                rgb,
                -1.0,
                0.22,
            );
            io_count.* += 1;
        }

        // 4. Stacked Alpine Stone Cairns (1..5 tapered stones silhouetted along ridges).
        for (self.stone_cairns.items) |cairn| {
            if (io_count.* + cairn.stone_count > out_boxes.len) {
                break;
            }
            const cwx: f64 = _f64(cairn.base_block[0]) + 0.5;
            const cwy: f64 = _f64(cairn.base_block[1]) + 0.5;
            const dx: f64 = cwx - player_w[0];
            const dy: f64 = cwy - player_w[1];
            if (dx * dx + dy * dy > 160.0 * 160.0) {
                continue;
            }
            const lx: f32 = _f32(cairn.base_block[0] - origin[0]) + 0.5;
            const ly: f32 = _f32(cairn.base_block[1] - origin[1]) + 0.5;
            var cur_z: f32 = _f32(cairn.base_block[2] - origin[2]) + 1.0;
            var s_idx: u8 = 0;
            while (s_idx < cairn.stone_count) : (s_idx += 1) {
                const frac: f32 = _f32(s_idx) / 4.0;
                const hw: f32 = mixF32(0.18, 0.075, frac);
                const hh: f32 = mixF32(0.085, 0.048, frac);
                const yaw: f32 = _f32((cairn.id +% s_idx) % 7) * 0.45;
                out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                    .{ lx, ly, cur_z + hh },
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

    /// Tier 3 (Best-Effort): HDR rising ember sparks, moisture/cooking steam, towering smoke plumes,
    /// and cold breath puffs. Never steals budget from Tier 1 or Tier 2.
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
                .steam => {
                    const s: f32 = p.size * (0.7 + 0.9 * (1.0 - life));
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        .{ lx, ly, lz },
                        .{ s, s, s },
                        p.age * 1.5,
                        0.2,
                        .{ 0.88, 0.90, 0.94 },
                        -1.0,
                    );
                },
                .smoke => {
                    // Expanding grey plume visible from afar as a natural campfire landmark!
                    const s: f32 = p.size * (0.9 + 2.8 * (1.0 - life));
                    const shade: f32 = mixF32(0.54, 0.30, life);
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        .{ lx, ly, lz },
                        .{ s, s, s * 0.85 },
                        p.age * 0.8,
                        0.15,
                        .{ shade, shade, shade + 0.03 },
                        -1.0,
                    );
                },
                .breath => {
                    const s: f32 = p.size * (0.6 + 1.2 * (1.0 - life));
                    out_boxes[io_count.*] = entities_fx.OrientedBoxInstance.fromYawPitch(
                        .{ lx, ly, lz },
                        .{ s, s, s },
                        p.age * 1.1,
                        0.0,
                        .{ 0.86, 0.92, 0.98 },
                        -1.0,
                    );
                },
            }
            io_count.* += 1;
        }
    }
};

// ============================================================================
// Milestone B2 Verification Tests
// ============================================================================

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
    _ = try world.getOrGenerateChunk(vfs, .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 });
    var wy: i32 = 2;
    while (wy < 14) : (wy += 1) {
        var wx: i32 = 2;
        while (wx < 14) : (wx += 1) {
            try world.setBlock(vfs, wx, wy, 10, .{ .typ = block_reg.built_ins.stone, .data = 0 });
            var wz: i32 = 11;
            while (wz <= 31) : (wz += 1) {
                try world.setBlock(vfs, wx, wy, wz, voxel.Block.air);
            }
        }
    }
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

test "B2.6 120-second Night Cold budget, rapid fire warming, and rock-wall LOS blocking" {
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

    // 1. Away from any fire for 115 s -> nearly frozen but still alive; by 122 s -> hypothermia!
    var sec: usize = 0;
    while (sec < 115) : (sec += 1) {
        bc.stepVitals(&world, &phys_world, night_clock, .{ 4.0, 4.0, 12.0 }, false, false, 1.0);
    }
    try expect(!bc.vitals.dead);
    try expect(bc.vitals.cold > 0.90 and bc.vitals.cold < 1.0);
    try expectEqual(SurvivalCue.freezing, bc.vitals.cue);

    // 2. Light a roaring campfire 1.5 m away -> cold drops from > 0.90 to 0.0 within 16 seconds!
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
    var warm_sec: usize = 0;
    while (warm_sec < 18) : (warm_sec += 1) {
        bc.stepVitals(&world, &phys_world, night_clock, .{ 4.0, 4.0, 12.0 }, false, false, 1.0);
    }
    try expect(bc.vitals.cold < 0.05);

    // 3. Build a solid stone wall between the fire (x=5.5) and player (x=4.0) -> warmth blocked!
    try world.setBlock(&vfs, 5, 4, 11, .{ .typ = block_reg.built_ins.stone, .data = 0 });
    try world.setBlock(&vfs, 5, 4, 12, .{ .typ = block_reg.built_ins.stone, .data = 0 });
    const blocked_warmth: f32 = bc.computeFireWarmthAt(&world, &phys_world, .{ 3.8, 4.0, 12.4 });
    try expect(blocked_warmth < 0.01);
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

    // Place a spruce trunk at (6, 6, 11) and tie an orange trail flag onto its +X face.
    try world.setBlock(&vfs, 6, 6, 11, .{ .typ = block_reg.built_ins.spruce_log, .data = 0 });
    try expect(bc.placeTrailFlag(&world, .{ 6, 6, 11 }, .{ 1, 0, 0 }, 0));
    try expectEqual(@as(usize, 1), bc.trail_flags.items.len);
    // Breaking the trunk removes attached flags automatically.
    try expectEqual(@as(u16, 1), bc.removeFlagsOnBlock(.{ 6, 6, 11 }));
    try expectEqual(@as(usize, 0), bc.trail_flags.items.len);

    // Stack a 5-stone ridge cairn on stone block (8, 8, 10), capping cleanly at 5.
    var s: usize = 0;
    while (s < 5) : (s += 1) {
        try expect(bc.placeOrStackCairn(&world, .{ 8, 8, 10 }));
    }
    try expect(!bc.placeOrStackCairn(&world, .{ 8, 8, 10 }));
    try expectEqual(@as(u8, 5), bc.stone_cairns.items[0].stone_count);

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
