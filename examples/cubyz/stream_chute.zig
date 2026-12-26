//! examples/cubyz/stream_chute.zig - Deterministic alpine waterfall & canoe-width rocky stream geometry,
//! plus shared multi-technique water seams (`WaterSample`, `WaterObstacle`, `StreamSource`).
//!
//! Pure CPU geometry & flow queries (zero GPU, zero allocations) shared across:
//!   - `landmarks.zig` & `terrain.zig`: carves a dramatic thin waterfall, rock plunge pool, and winding
//!     canoe-width rocky creek into the mountain shoulder flank of every lake+mountain landmark (leaving the
//!     starting clearing and straight-ahead peak sightline untouched).
//!   - `stream_fluid.zig`: builds a generic `StreamSource` (upstream emitters, sliding box anchor target,
//!     plunge-pool audio anchor, and distant waterfall ribbon nodes) from either a landmark `StreamChute` or,
//!     in Phase S3b, steep existing `terrain.zig` `is_stream` creeks.
//!   - `physics.zig`: queries unified `WaterSample` (`flowAt`) so dynamic firewood/sticks/logs and the future
//!     Phase S4 canoe float and ride the current seamlessly from rapids into calm lakes (and later shallow-water
//!     ripples and ocean waves via the exact same `WaterSample` struct).
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const dot = zm.dot;
const lerp = zm.lerp;
const smoothStep = zm.smoothStep;
const splat2 = zm.splat2;
const splat3 = zm.splat3;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const sinRad = zm.sinRad;

/// Number of polyline nodes defining one landmark waterfall + rocky stream run (16 smooth segments).
pub const node_count: usize = 17;
/// Maximum simultaneous upstream particle emitters passed to `stream_fluid_kernels`.
pub const max_emitters: usize = 4;
/// Maximum dynamic obstacles (player capsule + top nearby floating logs or future canoe OBB) shared by
/// both GPU particle `pressure` today and a future local 2D shallow-water ripple solver tomorrow.
pub const max_water_obstacles: usize = 4;
/// Maximum centerline nodes passed to the lightweight distant waterfall/rapids ribbon renderer.
pub const max_ribbon_nodes: usize = node_count;

/// Broad water domain classification shared across particles, calm lakes, future ripples, and ocean waves.
pub const WaterKind = enum(u8) {
    none = 0,
    lake = 1,
    stream = 2,
    waterfall = 3,
    ocean = 4,
};

/// Unified local water query result used by buoyancy, swimming, floating firewood/logs, and the future canoe.
pub const WaterSample = struct {
    wet: bool = false,
    kind: WaterKind = .none,
    /// Water surface height in world meters (Z-up).
    surface_z: f32 = 0.0,
    /// Local water depth above the bed in meters (0 when dry).
    depth: f32 = 0.0,
    /// Water flow velocity in world meters/second (Z-up; zero for calm lakes).
    velocity: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Approximate outward surface normal (unit Z-up).
    normal: Vec3 = .{ 0.0, 0.0, 1.0 },
    /// `0..1` whitewater turbulence intensity (peaks in waterfall plunge pool and rocky riffles).
    turbulence: f32 = 0.0,
};

/// Shared dynamic water obstacle (capsule or hull proxy) consumed by GPU particle `pressure` today and
/// designed to drive wakes in a future local 2D shallow-water ripple solver without duplicating plumbing.
pub const WaterObstacle = struct {
    /// Center position in world meters (Z-up).
    center_m: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Unit capsule axis in world space (vertical `{ 0, 0, 1 }` for the hiker, lengthwise for logs/canoe).
    axis_m: Vec3 = .{ 0.0, 0.0, 1.0 },
    /// Half-length along `axis_m` in meters (0 for a sphere).
    half_length_m: f32 = 0.0,
    /// Capsule radius in meters.
    radius_m: f32 = 0.0,
    /// Obstacle linear velocity in world meters/second (adds realistic bow splash & wake foam).
    velocity: Vec3 = .{ 0.0, 0.0, 0.0 },
    active: bool = false,
};

/// One upstream water particle emitter inside a `StreamSource`.
pub const StreamEmitter = struct {
    /// World position in meters (Z-up).
    pos_m: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Initial emission velocity in world meters/second (Z-up).
    velocity: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Horizontal half-width across the stream at the emitter mouth, in meters.
    half_width_m: f32 = 0.8,
    active: bool = false,
};

/// One cross-section sample along a distant waterfall/rapids ribbon (world meters, Z-up).
pub const RibbonNode = struct {
    pos_m: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Unit horizontal right vector perpendicular to downstream flow.
    right_xy: Vec2 = .{ 1.0, 0.0 },
    half_width_m: f32 = 1.0,
    /// Normalized arc coordinate (`0` at headwater, `1` at mouth) for animated UV scroll.
    arc_m: f32 = 0.0,
    /// `0..1` foam intensity (high on waterfall plunge & riffles).
    foam: f32 = 0.0,
};

/// Generic local stream descriptor consumed by `stream_fluid.zig` and `stream_fluid_kernels.zig`.
/// Decouples fluid simulation from `landmarks.Landmark` so both landmark waterfall chutes and steep
/// backcountry `terrain.zig` `is_stream` cascades drive the exact same local GPU fluid bubble.
pub const StreamSource = struct {
    active: bool = false,
    /// Horizontal + vertical distance from the query point to the nearest point on the stream, in meters.
    distance_m: f32 = 1.0e9,
    /// Desired center of the sliding `24 x 24 x 16 m` fluid simulation box in world meters.
    anchor_target_m: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Flat lake surface cutoff height in world meters (particles drifting past this into the lake recycle).
    lake_water_z_m: f32 = 0.0,
    /// Waterfall plunge-pool center in world meters (used for louder waterfall audio & mist cues).
    plunge_pos_m: Vec3 = .{ 0.0, 0.0, 0.0 },
    /// Dominant downstream unit tangent near the player (used for gentle slope assist).
    downstream_dir: Vec3 = .{ 1.0, 0.0, 0.0 },
    /// Whether the active box encloses the waterfall drop (used to scale waterfall mist & audio).
    has_waterfall: bool = false,
    /// Upstream particle inflow emitters (waterfall crest and/or upstream box entry).
    emitters: [max_emitters]StreamEmitter = @splat(.{}),
    emitter_count: u32 = 0,
    /// Centerline strip nodes for the lightweight distant waterfall/rapids ribbon.
    ribbon_nodes: [max_ribbon_nodes]RibbonNode = @splat(.{}),
    ribbon_count: u32 = 0,
};

/// One sample point along a deterministic landmark `StreamChute` polyline.
pub const Node = struct {
    /// Horizontal world coordinates in meters.
    xy: Vec2 = .{ 0.0, 0.0 },
    /// Carved rocky bed height above `lake_water_m`, in meters (`>= 0`).
    bed_rise_m: f32 = 0.0,
    /// Nominal flowing water depth above `bed_rise_m`, in meters.
    water_depth_m: f32 = 0.5,
    /// Half-width of the carved channel bed, in meters.
    half_width_m: f32 = 1.6,
    /// Target downstream flow speed in meters/second.
    speed_mps: f32 = 3.5,
    /// `0..1` cliff-face steepness factor (peaks along the vertical waterfall drop).
    cliff_weight: f32 = 0.0,
    /// `0..1` whitewater turbulence factor (peaks on waterfall plunge & rocky riffles).
    turbulence: f32 = 0.0,
    /// Cumulative arc length from the headwater spring, in meters.
    arc_m: f32 = 0.0,
};

/// Result of testing a terrain column `(x, y)` against a `StreamChute`.
pub const ColumnCarve = struct {
    /// `0..1` weight inside the carved rocky bed / plunge pool (paints `river_pebbles`).
    bed_weight: f32 = 0.0,
    /// `0..1` weight on the steep waterfall cliff face (paints `stone`).
    cliff_weight: f32 = 0.0,
    /// `0..1` forest clearing mask keeping trees, bushes, and reeds out of the chute & bank rim.
    openness: f32 = 0.0,
    /// Target ground height in world meters if `has_height` is true.
    ground_m: f32 = 0.0,
    has_height: bool = false,
};

/// Nearest-point projection onto a `StreamChute` centerline.
pub const NearestHit = struct {
    /// Lateral distance from the centerline in meters.
    lateral_m: f32 = 1.0e9,
    /// Segment index (`0..node_count - 2`) and local interpolation factor `0..1`.
    seg_index: usize = 0,
    seg_t: f32 = 0.0,
    /// Closest point on the centerline in horizontal world meters.
    closest_xy: Vec2 = .{ 0.0, 0.0 },
    /// Unit horizontal downstream tangent at `closest_xy`.
    tangent_xy: Vec2 = .{ 1.0, 0.0 },
    /// Interpolated chute attributes at `closest_xy`.
    bed_rise_m: f32 = 0.0,
    water_depth_m: f32 = 0.0,
    half_width_m: f32 = 1.0,
    speed_mps: f32 = 0.0,
    cliff_weight: f32 = 0.0,
    turbulence: f32 = 0.0,
    arc_m: f32 = 0.0,
    /// Downstream bed slope (`d(bed_rise)/d(arc)`, negative going downhill).
    slope: f32 = 0.0,
};

/// Input parameters needed from a `Landmark` to build its flank waterfall & stream chute.
pub const LandmarkSpec = struct {
    lake: Vec2,
    lake_radius_m: f32,
    /// Horizontal radius of the landmark mountain's foot (`150..180 m`) used to anchor the waterfall into real slope.
    foot_radius_m: f32 = 165.0,
    toward_peak: Vec2,
    /// `+1.0` or `-1.0` selecting the mountain's shoulder flank side.
    flank_sign: f32,
    /// Lake surface height in world meters (`noise.metersAt(water_z + 1)`).
    water_m: f32,
    /// Small deterministic wobble `[-1, 1]` from the landmark cell RNG.
    meander_phase: f32 = 0.0,
};

/// Precomputed deterministic waterfall + rocky rapids chute attached to a lake+mountain `Landmark`.
pub const StreamChute = struct {
    active: bool = false,
    water_m: f32 = 0.0,
    total_length_m: f32 = 0.0,
    /// Horizontal AABB padded by bank blend width so 99.5% of terrain columns reject in 4 comparisons.
    bounds_min: Vec2 = .{ 0.0, 0.0 },
    bounds_max: Vec2 = .{ 0.0, 0.0 },
    /// Index of the waterfall crest node and plunge-pool center node inside `nodes`.
    crest_index: usize = 3,
    plunge_index: usize = 5,
    nodes: [node_count]Node = @splat(.{}),

    /// Build a deterministic flank waterfall, plunge pool, and canoe-width winding stream for a lake+mountain
    /// landmark. Placed strictly on the `flank_sign` shoulder slope (`|v| >= 0.72 * lake_radius_m`, anchored up
    /// into the real mountain foot) so the waterfall carves a genuine rocky gorge into the mountainside while
    /// leaving the starting clearing and straight-ahead clearing-to-peak sightline untouched.
    pub fn initForLandmark(spec: LandmarkSpec) StreamChute {
        if (spec.lake_radius_m <= 1.0) {
            return .{};
        }
        const r: f32 = spec.lake_radius_m;
        const foot_r: f32 = @max(spec.foot_radius_m, 120.0);
        const u_dir: Vec2 = spec.toward_peak;
        const v_dir: Vec2 = .{ -u_dir[1] * spec.flank_sign, u_dir[0] * spec.flank_sign };
        const wiggle: f32 = clamp(spec.meander_phase, -1.0, 1.0);

        // 17 nodes forming a sheer alpine waterfall carved into the mountain slope + recessed rock plunge pool
        // + winding canoe-width rocky rapids descending cleanly into the alpine lake cove:
        //   0..2:  headwater rocky gorge cut into the elevated mountain flank (rise 10.60 .. 9.95 m)
        //   3:     thin waterfall crest lip (half_width 0.95 m -> ~1.9 m wide, rise 9.65 m)
        //   4:     sheer vertical stone cliff drop (1.6 m ahead of crest, rise 5.60 m -> 7.7 m sheer fall!)
        //   5..6:  recessed swirling rock plunge pool (3.6..7.2 m ahead of crest, half_width 2.45 m, rise 1.95 m)
        //   7..14: winding canoe-width rocky rapids (half_width 1.85..2.05 m -> ~3.8 m wide) descending to lake
        //   15..16: shallow rocky cove mouth merging smoothly into the lake shoreline (rise -> 0.0 m)
        const plunge_xy: Vec2 = spec.lake +
            u_dir * splat2(r + 0.22 * foot_r) +
            v_dir * splat2(0.76 * r + 14.0);
        const mouth_xy: Vec2 = spec.lake + u_dir * splat2(0.45 * r) + v_dir * splat2(0.78 * r);
        const run_delta: Vec2 = mouth_xy - plunge_xy;
        const run_len: f32 = @max(sqrt(dot(run_delta, run_delta)), 16.0);
        const down_dir: Vec2 = run_delta * splat2(1.0 / run_len);
        const right_dir: Vec2 = .{ down_dir[1], -down_dir[0] };

        const Profile = struct {
            /// Signed meters along `down_dir` from `plunge_xy` (`use_frac == false`),
            /// or `0..1` fraction along `run_delta`.
            along: f32,
            use_frac: bool,
            rise: f32,
            depth: f32,
            hw: f32,
            speed: f32,
            cliff: f32,
            turb: f32,
        };
        const profiles = [node_count]Profile{
            .{
                .along = -12.0,
                .use_frac = false,
                .rise = 10.60,
                .depth = 0.48,
                .hw = 1.20,
                .speed = 3.1,
                .cliff = 0.05,
                .turb = 0.25,
            },
            .{
                .along = -8.5,
                .use_frac = false,
                .rise = 10.30,
                .depth = 0.46,
                .hw = 1.10,
                .speed = 3.4,
                .cliff = 0.10,
                .turb = 0.30,
            },
            .{
                .along = -5.5,
                .use_frac = false,
                .rise = 9.95,
                .depth = 0.44,
                .hw = 1.00,
                .speed = 3.8,
                .cliff = 0.25,
                .turb = 0.40,
            },
            .{
                .along = -3.6,
                .use_frac = false,
                .rise = 9.65,
                .depth = 0.42,
                .hw = 0.95,
                .speed = 4.4,
                .cliff = 0.95,
                .turb = 0.85,
            },
            .{
                .along = -2.0,
                .use_frac = false,
                .rise = 5.60,
                .depth = 0.55,
                .hw = 1.25,
                .speed = 8.4,
                .cliff = 1.00,
                .turb = 1.00,
            },
            .{
                .along = 0.0,
                .use_frac = false,
                .rise = 1.95,
                .depth = 1.15,
                .hw = 2.45,
                .speed = 5.2,
                .cliff = 0.35,
                .turb = 1.00,
            },
            .{
                .along = 3.6,
                .use_frac = false,
                .rise = 1.85,
                .depth = 0.95,
                .hw = 2.30,
                .speed = 3.9,
                .cliff = 0.05,
                .turb = 0.72,
            },
            .{
                .along = 7.6,
                .use_frac = false,
                .rise = 1.62,
                .depth = 0.72,
                .hw = 1.90,
                .speed = 4.4,
                .cliff = 0.00,
                .turb = 0.55,
            },
            .{
                .along = 0.26,
                .use_frac = true,
                .rise = 1.38,
                .depth = 0.66,
                .hw = 1.85,
                .speed = 4.7,
                .cliff = 0.00,
                .turb = 0.68,
            },
            .{
                .along = 0.37,
                .use_frac = true,
                .rise = 1.12,
                .depth = 0.64,
                .hw = 1.90,
                .speed = 4.8,
                .cliff = 0.00,
                .turb = 0.78,
            },
            .{
                .along = 0.48,
                .use_frac = true,
                .rise = 0.88,
                .depth = 0.62,
                .hw = 1.95,
                .speed = 4.4,
                .cliff = 0.00,
                .turb = 0.58,
            },
            .{
                .along = 0.59,
                .use_frac = true,
                .rise = 0.64,
                .depth = 0.60,
                .hw = 1.95,
                .speed = 4.5,
                .cliff = 0.00,
                .turb = 0.70,
            },
            .{
                .along = 0.70,
                .use_frac = true,
                .rise = 0.42,
                .depth = 0.60,
                .hw = 2.00,
                .speed = 4.1,
                .cliff = 0.00,
                .turb = 0.60,
            },
            .{
                .along = 0.80,
                .use_frac = true,
                .rise = 0.24,
                .depth = 0.60,
                .hw = 2.05,
                .speed = 3.5,
                .cliff = 0.00,
                .turb = 0.42,
            },
            .{
                .along = 0.88,
                .use_frac = true,
                .rise = 0.11,
                .depth = 0.62,
                .hw = 2.15,
                .speed = 2.8,
                .cliff = 0.00,
                .turb = 0.28,
            },
            .{
                .along = 0.95,
                .use_frac = true,
                .rise = 0.02,
                .depth = 0.65,
                .hw = 2.30,
                .speed = 2.1,
                .cliff = 0.00,
                .turb = 0.16,
            },
            .{
                .along = 1.00,
                .use_frac = true,
                .rise = 0.00,
                .depth = 0.70,
                .hw = 2.50,
                .speed = 1.4,
                .cliff = 0.00,
                .turb = 0.10,
            },
        };

        var chute: StreamChute = .{
            .active = true,
            .water_m = spec.water_m,
            .bounds_min = .{ 1.0e9, 1.0e9 },
            .bounds_max = .{ -1.0e9, -1.0e9 },
        };
        var arc_m: f32 = 0.0;
        for (profiles, 0..) |p, idx| {
            // Subtle seed-driven S-bend meander strictly along the mid-stream rapids (zero at crest & mouth).
            const t_norm: f32 = _f32(idx) / _f32(node_count - 1);
            const s_wave: f32 = sinRad((t_norm - 0.45) * 6.2831853);
            const bend: f32 = (2.4 + 1.4 * wiggle) * s_wave * smoothStep(0.42, 0.56, t_norm) *
                (1.0 - smoothStep(0.80, 0.96, t_norm));
            const along_m: f32 = if (p.use_frac) @max(p.along * run_len, 11.5) else p.along;
            const xy: Vec2 = plunge_xy + down_dir * splat2(along_m) + right_dir * splat2(bend);
            if (idx > 0) {
                arc_m += zm.distance(chute.nodes[idx - 1].xy, xy);
            }
            chute.nodes[idx] = .{
                .xy = xy,
                .bed_rise_m = p.rise,
                .water_depth_m = p.depth,
                .half_width_m = p.hw,
                .speed_mps = p.speed,
                .cliff_weight = p.cliff,
                .turbulence = p.turb,
                .arc_m = arc_m,
            };
            const pad_m: f32 = p.hw + 15.0;
            chute.bounds_min = .{ @min(chute.bounds_min[0], xy[0] - pad_m), @min(chute.bounds_min[1], xy[1] - pad_m) };
            chute.bounds_max = .{ @max(chute.bounds_max[0], xy[0] + pad_m), @max(chute.bounds_max[1], xy[1] + pad_m) };
        }
        chute.total_length_m = arc_m;
        return chute;
    }

    /// Fast 4-comparison horizontal bounding-box reject before projecting onto polyline segments.
    pub inline fn boundsContain(self: *const StreamChute, place_xy: Vec2) bool {
        return self.active and
            place_xy[0] >= self.bounds_min[0] and place_xy[0] <= self.bounds_max[0] and
            place_xy[1] >= self.bounds_min[1] and place_xy[1] <= self.bounds_max[1];
    }

    /// Exact 2D closest-point projection onto the 16-segment chute centerline.
    pub fn nearestOnCenterline(self: *const StreamChute, place_xy: Vec2) NearestHit {
        var best_dist_sq: f32 = 1.0e18;
        var best_seg: usize = 0;
        var best_t: f32 = 0.0;
        var best_xy: Vec2 = self.nodes[0].xy;

        for (0..node_count - 1) |i| {
            const a: Vec2 = self.nodes[i].xy;
            const b: Vec2 = self.nodes[i + 1].xy;
            const ab: Vec2 = b - a;
            const len_sq: f32 = dot(ab, ab);
            const t: f32 = if (len_sq > 1.0e-6) clamp01(dot(place_xy - a, ab) / len_sq) else 0.0;
            const proj: Vec2 = a + ab * splat2(t);
            const diff: Vec2 = place_xy - proj;
            const dist_sq: f32 = dot(diff, diff);
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                best_seg = i;
                best_t = t;
                best_xy = proj;
            }
        }

        const n0: Node = self.nodes[best_seg];
        const n1: Node = self.nodes[best_seg + 1];
        const seg_vec: Vec2 = n1.xy - n0.xy;
        const seg_len: f32 = @max(sqrt(dot(seg_vec, seg_vec)), 1.0e-4);
        return .{
            .lateral_m = sqrt(best_dist_sq),
            .seg_index = best_seg,
            .seg_t = best_t,
            .closest_xy = best_xy,
            .tangent_xy = seg_vec * splat2(1.0 / seg_len),
            .bed_rise_m = lerp(n0.bed_rise_m, n1.bed_rise_m, best_t),
            .water_depth_m = lerp(n0.water_depth_m, n1.water_depth_m, best_t),
            .half_width_m = lerp(n0.half_width_m, n1.half_width_m, best_t),
            .speed_mps = lerp(n0.speed_mps, n1.speed_mps, best_t),
            .cliff_weight = lerp(n0.cliff_weight, n1.cliff_weight, best_t),
            .turbulence = lerp(n0.turbulence, n1.turbulence, best_t),
            .arc_m = lerp(n0.arc_m, n1.arc_m, best_t),
            .slope = (n1.bed_rise_m - n0.bed_rise_m) / seg_len,
        };
    }

    /// Evaluate bed/cliff/clearing imprint for `landmarks.Landmark.imprintAt` (zero height mutation yet).
    pub fn columnImprint(
        self: *const StreamChute,
        place_xy: Vec2,
        from_shore_m: f32,
    ) ColumnCarve {
        if (!self.boundsContain(place_xy) or from_shore_m <= 0.0) {
            return .{};
        }
        const hit: NearestHit = self.nearestOnCenterline(place_xy);
        const gorge_t: f32 = 1.0 - smoothStep(self.nodes[4].arc_m, self.nodes[7].arc_m, hit.arc_m);
        const bank_w: f32 = 7.5 + 6.0 * gorge_t;
        if (hit.lateral_m >= hit.half_width_m + bank_w) {
            return .{};
        }
        // Taper smoothly near the headwater spring and shoreline.
        const head_fade: f32 = smoothStep(0.0, 2.5, hit.arc_m);
        const shore_fade: f32 = smoothStep(0.0, 1.8, from_shore_m);
        const norm_d: f32 = hit.lateral_m / @max(hit.half_width_m, 0.5);
        const bed_w: f32 = (1.0 - smoothStep(0.85, 1.35, norm_d)) * head_fade * shore_fade;
        // Paint exposed alpine stone across both the sheer waterfall drop and its flanking horseshoe cliff walls.
        const gorge_wall_w: f32 = gorge_t * smoothStep(0.75, 1.25, norm_d) *
            (1.0 - smoothStep(hit.half_width_m + 3.0, hit.half_width_m + 9.0, hit.lateral_m));
        const cliff_w: f32 = @max(
            hit.cliff_weight * (1.0 - smoothStep(0.75, 2.40, norm_d)),
            gorge_wall_w * 0.85,
        ) * head_fade * shore_fade;
        // Clear trees from the water channel, rocky plunge bank, and waterfall sightline corridor.
        const clear_pad_m: f32 = 3.4 + 1.8 * gorge_t;
        const clear_w: f32 = (1.0 - smoothStep(hit.half_width_m + 0.6, hit.half_width_m + clear_pad_m, hit.lateral_m)) *
            head_fade * shore_fade;
        return .{
            .bed_weight = bed_w,
            .cliff_weight = cliff_w,
            .openness = clear_w,
        };
    }

    /// Carve the recessed rocky waterfall gorge, horseshoe cliff alcove, plunge pool, and graded rapids bed into
    /// `natural_ground_m` inside `landmarks.Landmark.groundAt`. Never lowers dry bank terrain below `water_m`
    /// outside `from_shore_m <= 0`, preserving the flat-lake containment invariant tested in `terrain.zig`.
    pub fn carveGround(
        self: *const StreamChute,
        place_xy: Vec2,
        from_shore_m: f32,
        natural_ground_m: f32,
    ) f32 {
        if (!self.boundsContain(place_xy) or from_shore_m <= 0.0) {
            return natural_ground_m;
        }
        const hit: NearestHit = self.nearestOnCenterline(place_xy);
        // Wide horseshoe cliff buttress along the headwater & waterfall drop (`nodes[0..5]`) tapering smoothly
        // to sturdy rocky creek banks along the plunge pool and canoe-width rapids (`nodes[6..16]`).
        const crest_arc: f32 = self.nodes[self.crest_index].arc_m;
        const plunge_arc: f32 = self.nodes[self.plunge_index].arc_m;
        const gorge_t: f32 = 1.0 - smoothStep(crest_arc + 1.0, plunge_arc + 5.5, hit.arc_m);
        const bank_w: f32 = 8.0 + 6.0 * gorge_t;
        if (hit.lateral_m >= hit.half_width_m + bank_w) {
            return natural_ground_m;
        }

        const head_fade: f32 = smoothStep(0.0, 2.4, hit.arc_m);
        const shore_fade: f32 = smoothStep(1.5, 6.5, from_shore_m);
        const norm_d: f32 = hit.lateral_m / @max(hit.half_width_m, 0.5);

        // Smooth U-shaped pebble/rock bed inside `|d| <= half_width`.
        const u_shape: f32 = clamp01(norm_d);
        const channel_bed_m: f32 = self.water_m - 0.12 + hit.bed_rise_m + 0.28 * u_shape * u_shape;

        // Flanking canyon rock walls stay TALL around the waterfall crest and sheer cliff drop (like a real
        // recessed horseshoe cliff notch cut into the mountain face) so falling water is physically boxed in on
        // left, back, and right and can never spill sideways into the woods!
        const crest_wall_m: f32 = self.water_m + self.nodes[self.crest_index].bed_rise_m + 2.4;
        const plunge_wall_t: f32 = 1.0 - smoothStep(plunge_arc, plunge_arc + 14.0, hit.arc_m);
        const rapids_wall_m: f32 = self.water_m + hit.bed_rise_m + (1.55 + 0.80 * plunge_wall_t);
        const bank_rim_m: f32 = lerp(rapids_wall_m, crest_wall_m, gorge_t);

        const inside_t: f32 = (1.0 - smoothStep(0.84, 1.20, norm_d)) * head_fade * shore_fade;
        const plateau_m: f32 = 2.2 + 2.2 * gorge_t;
        const rim_guard_t: f32 = smoothStep(0.88, 1.24, norm_d) *
            (1.0 - smoothStep(hit.half_width_m + plateau_m, hit.half_width_m + bank_w, hit.lateral_m)) *
            head_fade * shore_fade;
        const shoulder_height_m: f32 = lerp(natural_ground_m, @max(natural_ground_m, bank_rim_m), rim_guard_t);
        const carved_m: f32 = lerp(shoulder_height_m, channel_bed_m, inside_t);

        // Never drop a dry shore column below block `water_z` (`water_m - 0.15` floors to `water_z`).
        return @max(carved_m, self.water_m - 0.15);
    }

    /// Unified `WaterSample` query along the waterfall & rocky rapids chute (used by floating firewood/logs,
    /// player wading push, and future Phase S4 canoe buoyancy).
    pub fn flowAt(self: *const StreamChute, world_pos: Vec3) WaterSample {
        const xy: Vec2 = .{ world_pos[0], world_pos[1] };
        if (!self.boundsContain(xy)) {
            return .{};
        }
        const hit: NearestHit = self.nearestOnCenterline(xy);
        if (hit.lateral_m > hit.half_width_m * 1.15) {
            return .{};
        }
        const bed_z: f32 = self.water_m + hit.bed_rise_m;
        const is_fall: bool = hit.cliff_weight > 0.45;
        const surface_z: f32 = bed_z + hit.water_depth_m;
        const min_z: f32 = if (is_fall) self.water_m + 2.4 else bed_z - 0.35;
        const head_pad: f32 = if (is_fall) 1.6 else 0.35;
        const max_z: f32 = surface_z + head_pad;
        if (world_pos[2] < min_z or world_pos[2] > max_z) {
            return .{};
        }

        const edge_factor: f32 = 1.0 - smoothStep(0.65, 1.15, hit.lateral_m / @max(hit.half_width_m, 0.5));
        const depth: f32 = @max(surface_z - world_pos[2], 0.05) * edge_factor;
        // 3D downstream flow tangent following bed slope (steep downward plunge on the waterfall face).
        const raw_dir: Vec3 = .{
            hit.tangent_xy[0],
            hit.tangent_xy[1],
            clamp(hit.slope, -3.5, 0.0),
        };
        const dir_len: f32 = @max(
            sqrt(raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]),
            1.0e-4,
        );
        const flow_dir: Vec3 = raw_dir * splat3(1.0 / dir_len);
        const speed: f32 = hit.speed_mps * (0.45 + 0.55 * edge_factor);

        // Approximate surface normal tilted slightly downstream on slopes.
        const n_raw: Vec3 = .{
            -hit.tangent_xy[0] * clamp(hit.slope, -0.5, 0.0),
            -hit.tangent_xy[1] * clamp(hit.slope, -0.5, 0.0),
            1.0,
        };
        const n_len: f32 = @max(
            sqrt(n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]),
            1.0e-4,
        );
        return .{
            .wet = true,
            .kind = if (is_fall) .waterfall else .stream,
            .surface_z = surface_z,
            .depth = depth,
            .velocity = flow_dir * splat3(speed),
            .normal = n_raw * splat3(1.0 / n_len),
            .turbulence = hit.turbulence * edge_factor,
        };
    }

    /// Build a generic `StreamSource` centered around `player_pos` for `stream_fluid.zig`.
    /// Places upstream emitters at the waterfall crest when the waterfall lies inside the sliding box,
    /// and/or at the upstream box entry along the spline when hiking or canoeing further down the rapids.
    pub fn buildStreamSource(
        self: *const StreamChute,
        player_pos: Vec3,
        box_half_xy_m: f32,
    ) StreamSource {
        if (!self.active) {
            return .{};
        }
        const hit: NearestHit = self.nearestOnCenterline(.{ player_pos[0], player_pos[1] });
        const bed_z: f32 = self.water_m + hit.bed_rise_m;
        const dz: f32 = player_pos[2] - (bed_z + hit.water_depth_m * 0.5);
        const dist_m: f32 = sqrt(hit.lateral_m * hit.lateral_m + dz * dz);

        // Anchor the sliding box on the nearest point along the chute; bias slightly toward the waterfall
        // plunge when standing near the falls so both crest and plunge pool sit comfortably inside the box.
        const crest_node: Node = self.nodes[self.crest_index];
        const plunge_node: Node = self.nodes[self.plunge_index];
        const plunge_pos: Vec3 = .{ plunge_node.xy[0], plunge_node.xy[1], self.water_m + plunge_node.bed_rise_m + 0.6 };
        const crest_pos: Vec3 = .{ crest_node.xy[0], crest_node.xy[1], self.water_m + crest_node.bed_rise_m + 0.65 };

        var anchor_target: Vec3 = .{
            hit.closest_xy[0],
            hit.closest_xy[1],
            bed_z + hit.water_depth_m + 0.5,
        };
        const to_plunge_xy: f32 = zm.distance(vec2(player_pos[0], player_pos[1]), plunge_node.xy);
        const near_falls: bool = to_plunge_xy < box_half_xy_m + 10.0;
        if (near_falls) {
            // Pull anchor horizontally and vertically toward the waterfall plunge so the entire crest -> sheer fall
            // -> plunge pool -> outflow fits comfortably inside the 24 x 24 x 16 m box while admiring the falls.
            const pull: f32 = smoothStep(box_half_xy_m + 10.0, 14.0, to_plunge_xy);
            anchor_target[0] = lerp(anchor_target[0], plunge_node.xy[0], pull * 0.85);
            anchor_target[1] = lerp(anchor_target[1], plunge_node.xy[1], pull * 0.85);
            anchor_target[2] = lerp(anchor_target[2], self.water_m + 6.4, pull);
        }

        // Fill upstream emitters: always include the waterfall crest when inside the active box, plus an
        // upstream entry emitter ~9 m uphill from the anchor when the player moves downstream along the creek.
        var emitters: [max_emitters]StreamEmitter = @splat(.{});
        var emitter_count: u32 = 0;

        const crest_in_box: bool = @abs(crest_pos[0] - anchor_target[0]) <= box_half_xy_m - 1.5 and
            @abs(crest_pos[1] - anchor_target[1]) <= box_half_xy_m - 1.5;
        if (crest_in_box) {
            const c_dir: Vec2 = self.tangentAt(self.crest_index);
            // Emitter 0: narrow waterfall crest lip pouring cleanly over the sheer rock face.
            emitters[emitter_count] = .{
                .pos_m = .{ crest_pos[0] + c_dir[0] * 0.55, crest_pos[1] + c_dir[1] * 0.55, crest_pos[2] + 0.05 },
                .velocity = .{ c_dir[0] * 1.9, c_dir[1] * 1.9, -2.2 },
                .half_width_m = crest_node.half_width_m * 0.45,
                .active = true,
            };
            emitter_count += 1;
            // Emitter 1: headwater approach feeding smoothly into the crest notch.
            const head_node: Node = self.nodes[2];
            const h_dir: Vec2 = self.tangentAt(2);
            const head_pos: Vec3 = .{ head_node.xy[0], head_node.xy[1], self.water_m + head_node.bed_rise_m + 0.45 };
            if (@abs(head_pos[0] - anchor_target[0]) <= box_half_xy_m - 1.5 and
                @abs(head_pos[1] - anchor_target[1]) <= box_half_xy_m - 1.5)
            {
                emitters[emitter_count] = .{
                    .pos_m = head_pos,
                    .velocity = .{ h_dir[0] * 2.2, h_dir[1] * 2.2, -0.45 },
                    .half_width_m = head_node.half_width_m * 0.48,
                    .active = true,
                };
                emitter_count += 1;
            }
        }

        // Upstream box-entry emitter for downstream rapids sections (when crest is behind the box, or to keep
        // downstream reaches supplied with steady flow as the player walks/canoes toward the lake).
        if (emitter_count == 0) {
            const upstream_arc: f32 = @max(hit.arc_m - (box_half_xy_m - 3.5), 0.0);
            const up_sample: Node = self.sampleAtArc(upstream_arc);
            const up_dir: Vec2 = self.tangentAtArc(upstream_arc);
            emitters[emitter_count] = .{
                .pos_m = .{ up_sample.xy[0], up_sample.xy[1], self.water_m + up_sample.bed_rise_m + 0.65 },
                .velocity = .{ up_dir[0] * up_sample.speed_mps * 0.85, up_dir[1] * up_sample.speed_mps * 0.85, -0.40 },
                .half_width_m = up_sample.half_width_m * 0.58,
                .active = true,
            };
            emitter_count += 1;
        }

        // Pack centerline ribbon strip for the lightweight distant waterfall/rapids visual cue.
        // Steep cliff nodes nudge slightly forward along `dir_xy` so the distant sheet never clips rock steps.
        var ribbon: [max_ribbon_nodes]RibbonNode = @splat(.{});
        for (self.nodes, 0..) |node, idx| {
            const dir_xy: Vec2 = self.tangentAt(idx);
            const right_xy: Vec2 = .{ dir_xy[1], -dir_xy[0] };
            const cliff_push: f32 = 0.85 * node.cliff_weight;
            ribbon[idx] = .{
                .pos_m = .{
                    node.xy[0] + dir_xy[0] * cliff_push,
                    node.xy[1] + dir_xy[1] * cliff_push,
                    self.water_m + node.bed_rise_m + node.water_depth_m * 0.65 + 0.25 * node.cliff_weight,
                },
                .right_xy = right_xy,
                .half_width_m = node.half_width_m * (0.92 + 0.28 * node.cliff_weight),
                .arc_m = node.arc_m,
                .foam = clamp01(node.turbulence * 0.75 + node.cliff_weight * 0.55),
            };
        }

        const dir_raw: Vec3 = .{ hit.tangent_xy[0], hit.tangent_xy[1], clamp(hit.slope, -1.0, 0.0) };
        const dir_len: f32 = @max(
            sqrt(dir_raw[0] * dir_raw[0] + dir_raw[1] * dir_raw[1] + dir_raw[2] * dir_raw[2]),
            1.0e-4,
        );
        return .{
            .active = true,
            .distance_m = dist_m,
            .anchor_target_m = anchor_target,
            .lake_water_z_m = self.water_m,
            .plunge_pos_m = plunge_pos,
            .downstream_dir = dir_raw * splat3(1.0 / dir_len),
            .has_waterfall = near_falls,
            .emitters = emitters,
            .emitter_count = emitter_count,
            .ribbon_nodes = ribbon,
            .ribbon_count = node_count,
        };
    }

    fn tangentAt(self: *const StreamChute, idx: usize) Vec2 {
        const prev_idx: usize = if (idx > 0) idx - 1 else 0;
        const next_idx: usize = @min(idx + 1, node_count - 1);
        const delta: Vec2 = self.nodes[next_idx].xy - self.nodes[prev_idx].xy;
        const len: f32 = @max(sqrt(dot(delta, delta)), 1.0e-4);
        return delta * splat2(1.0 / len);
    }

    fn sampleAtArc(self: *const StreamChute, target_arc: f32) Node {
        if (target_arc <= 0.0) {
            return self.nodes[0];
        }
        for (0..node_count - 1) |i| {
            const n0: Node = self.nodes[i];
            const n1: Node = self.nodes[i + 1];
            if (target_arc <= n1.arc_m or i == node_count - 2) {
                const span: f32 = @max(n1.arc_m - n0.arc_m, 1.0e-4);
                const t: f32 = clamp01((target_arc - n0.arc_m) / span);
                return .{
                    .xy = n0.xy + (n1.xy - n0.xy) * splat2(t),
                    .bed_rise_m = lerp(n0.bed_rise_m, n1.bed_rise_m, t),
                    .water_depth_m = lerp(n0.water_depth_m, n1.water_depth_m, t),
                    .half_width_m = lerp(n0.half_width_m, n1.half_width_m, t),
                    .speed_mps = lerp(n0.speed_mps, n1.speed_mps, t),
                    .cliff_weight = lerp(n0.cliff_weight, n1.cliff_weight, t),
                    .turbulence = lerp(n0.turbulence, n1.turbulence, t),
                    .arc_m = lerp(n0.arc_m, n1.arc_m, t),
                };
            }
        }
        return self.nodes[node_count - 1];
    }

    fn tangentAtArc(self: *const StreamChute, target_arc: f32) Vec2 {
        for (0..node_count - 1) |i| {
            if (target_arc <= self.nodes[i + 1].arc_m or i == node_count - 2) {
                const delta: Vec2 = self.nodes[i + 1].xy - self.nodes[i].xy;
                const len: f32 = @max(sqrt(dot(delta, delta)), 1.0e-4);
                return delta * splat2(1.0 / len);
            }
        }
        return self.tangentAt(node_count - 1);
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "landmark stream chute drops monotonically from waterfall crest to lake and clears the trailhead" {
    const spec: LandmarkSpec = .{
        .lake = .{ 100.0, 200.0 },
        .lake_radius_m = 52.0,
        .toward_peak = .{ 0.0, -1.0 },
        .flank_sign = 1.0,
        .water_m = 21.3333,
        .meander_phase = 0.35,
    };
    const chute: StreamChute = .initForLandmark(spec);
    try expect(chute.active);
    try expect(chute.total_length_m > 60.0 and chute.total_length_m < 140.0);

    // Bed height must descend monotonically from headwater shelf -> waterfall -> plunge pool -> lake mouth.
    for (0..node_count - 1) |i| {
        try expect(chute.nodes[i].bed_rise_m >= chute.nodes[i + 1].bed_rise_m);
    }
    // Thin waterfall drop (~7.7 m drop from crest to plunge pool, narrow crest ~1.9 m wide).
    const drop_m: f32 = chute.nodes[chute.crest_index].bed_rise_m - chute.nodes[chute.plunge_index].bed_rise_m;
    try expect(drop_m >= 7.0 and drop_m <= 9.0);
    try expect(chute.nodes[chute.crest_index].half_width_m <= 1.1);
    // Rapids channel stays wide enough for future canoe riding (~3.5-4.2 m wide).
    try expect(chute.nodes[9].half_width_m >= 1.8);
    // Mouth meets lake level cleanly.
    try expectApproxEqAbs(@as(f32, 0.0), chute.nodes[node_count - 1].bed_rise_m, 1.0e-4);

    // Clearing and straight-ahead clearing->peak line lie completely outside the chute bounding box.
    const clearing: Vec2 = spec.lake - spec.toward_peak * splat2(spec.lake_radius_m + 15.0);
    try expect(!chute.boundsContain(clearing));
    for (0..40) |step| {
        const along: Vec2 = clearing + spec.toward_peak * splat2(_f32(step) * 5.0);
        try expect(!chute.boundsContain(along));
    }

    // Carving never lowers any dry shore column below block `water_z` (`water_m - 0.15`).
    for (chute.nodes) |node| {
        const carved: f32 = chute.carveGround(node.xy, 0.5, spec.water_m - 10.0);
        try expect(carved >= spec.water_m - 0.16);
    }
}

test "stream chute flowAt and buildStreamSource return valid downstream flow and emitters" {
    const chute: StreamChute = .initForLandmark(.{
        .lake = .{ 0.0, 0.0 },
        .lake_radius_m = 48.0,
        .toward_peak = .{ 0.0, -1.0 },
        .flank_sign = -1.0,
        .water_m = 10.0,
        .meander_phase = -0.2,
    });
    const fall_node: Node = chute.nodes[4];
    const fall_sample: WaterSample = chute.flowAt(.{
        fall_node.xy[0],
        fall_node.xy[1],
        chute.water_m + fall_node.bed_rise_m + 0.2,
    });
    try expect(fall_sample.wet);
    try expect(fall_sample.kind == .waterfall);
    try expect(fall_sample.velocity[2] < -2.0);
    try expect(fall_sample.turbulence > 0.7);

    const rapid_node: Node = chute.nodes[9];
    const rapid_sample: WaterSample = chute.flowAt(.{
        rapid_node.xy[0],
        rapid_node.xy[1],
        chute.water_m + rapid_node.bed_rise_m + 0.3,
    });
    try expect(rapid_sample.wet);
    try expect(rapid_sample.kind == .stream);
    const speed_xy: f32 = sqrt(rapid_sample.velocity[0] * rapid_sample.velocity[0] +
        rapid_sample.velocity[1] * rapid_sample.velocity[1]);
    try expect(speed_xy > 2.5);

    // Near the waterfall plunge pool, buildStreamSource populates waterfall crest emitter(s) + ribbon.
    const plunge: Node = chute.nodes[chute.plunge_index];
    const src_falls: StreamSource = chute.buildStreamSource(
        .{ plunge.xy[0], plunge.xy[1], chute.water_m + plunge.bed_rise_m + 1.0 },
        12.0,
    );
    try expect(src_falls.active);
    try expect(src_falls.has_waterfall);
    try expect(src_falls.emitter_count >= 1);
    try expect(src_falls.ribbon_count == node_count);

    // Further down the rapids near the lake mouth, buildStreamSource still supplies an upstream box emitter.
    const low: Node = chute.nodes[13];
    const src_low: StreamSource = chute.buildStreamSource(
        .{ low.xy[0], low.xy[1], chute.water_m + low.bed_rise_m + 1.0 },
        12.0,
    );
    try expect(src_low.active);
    try expect(src_low.emitter_count >= 1);
}
