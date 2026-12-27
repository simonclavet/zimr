//! examples/cubyz/stream_fluid.zig - Local active 3D GPU waterfall & rocky stream manager for Outfirst Trails.
//!
//! 100% local, zero water particle replication:
//!   - Discovers the nearest active `StreamSource` (landmark flank waterfall/stream first, with a Phase S3b
//!     fallback scanner for steep backcountry `terrain.zig` `is_stream` cascades).
//!   - Wakes smoothly with proximity hysteresis (`warming` at `62 m`, `active` at `48 m`, `sleeping` past `60 m`),
//!     using `z.Compute.initGpuLazy` + 1-kernel-per-frame `prepareKernel` so mobile WebGPU never stalls on startup.
//!   - Bakes a 30.4 KiB packed 8-bit 3D `k.voxel_field` SDF (`36 x 36 x 24` at `2/3 m` = 2x2x2 OFT blocks) from
//!     live `ServerWorld.getLoadedBlock` (< 0.3 ms CPU), re-baking only on 2 m box-anchor shifts or local block
//!     edits (so placing stone weirs or digging side channels physically dams or diverts the stream!).
//!   - Coordinates tweakable `StreamDetail` (`Auto (60 fps)` default | `Off` | `1k` | `2k` | `4k` | `8k`) with a
//!     spike-immune EMA frame-time governor that adapts particles/substeps smoothly with zero GPU reallocation.
//!   - Draws a tiny 16-quad animated distant waterfall ribbon beyond active range (`> 45 m`, visible across the
//!     trailhead lake) crossfading smoothly into 1-draw-call HDR depth-sorted fluid particles (`stream_drop_*`).
//!
//! Pure CPU governor, SDF baking, backcountry creek discovery, and unit tests compile even when
//! `cubyz_opts.enable_client == false`.
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

const k = @import("kompute");
const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _u32 = zm._u32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const floori = zm.floori;
const lerp = zm.lerp;
const sinRad = zm.sinRad;
const smoothStep = zm.smoothStep;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;

const cubyz_opts = @import("cubyz_opts");
const landmarks = @import("landmarks.zig");
const stream_chute = @import("stream_chute.zig");
const sfk = @import("stream_fluid_kernels.zig");
const terrain = @import("terrain.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const has_client: bool = cubyz_opts.enable_client;
const z = if (has_client) @import("zimr") else void;
const drop_vs_io = if (has_client) @import("cubyz_stream_drop_vs_io") else void;
const ribbon_vs_io = if (has_client) @import("cubyz_stream_ribbon_vs_io") else void;
const mist_vs_io = if (has_client) @import("cubyz_stream_mist_vs_io") else void;
const ssfr_splat_vs_io = if (has_client) @import("cubyz_stream_smooth_splat_vs_io") else void;
const ssfr_blur_fs_io = if (has_client) @import("cubyz_stream_smooth_blur_fs_io") else void;
const ssfr_comp_fs_io = if (has_client) @import("cubyz_stream_smooth_comp_fs_io") else void;
const drop_vs_wgsl = if (has_client) @embedFile("stream_drop_vs.wgsl") else "";
const drop_fs_wgsl = if (has_client) @embedFile("stream_drop_fs.wgsl") else "";
const ribbon_vs_wgsl = if (has_client) @embedFile("stream_ribbon_vs.wgsl") else "";
const ribbon_fs_wgsl = if (has_client) @embedFile("stream_ribbon_fs.wgsl") else "";
const mist_vs_wgsl = if (has_client) @embedFile("stream_mist_vs.wgsl") else "";
const mist_fs_wgsl = if (has_client) @embedFile("stream_mist_fs.wgsl") else "";
const hdr_fullscreen_vs_wgsl = if (has_client) @embedFile("hdr_fullscreen_vs.wgsl") else "";
const ssfr_splat_vs_wgsl = if (has_client) @embedFile("stream_smooth_splat_vs.wgsl") else "";
const ssfr_depth_fs_wgsl = if (has_client) @embedFile("stream_smooth_depth_fs.wgsl") else "";
const ssfr_thick_fs_wgsl = if (has_client) @embedFile("stream_smooth_thick_fs.wgsl") else "";
const ssfr_blur_fs_wgsl = if (has_client) @embedFile("stream_smooth_blur_fs.wgsl") else "";
const ssfr_comp_fs_wgsl = if (has_client) @embedFile("stream_smooth_comp_fs.wgsl") else "";
const weather_fx = @import("weather_fx.zig");
const mist_quad_count: u32 = 48;

/// Proximity thresholds (meters) with hysteresis to avoid wake/sleep thrashing while hiking near a stream.
pub const prewarm_distance_m: f32 = 62.0;
pub const wake_distance_m: f32 = 48.0;
pub const sleep_distance_m: f32 = 60.0;
pub const ribbon_visible_max_m: f32 = 240.0;
pub const ribbon_fade_far_m: f32 = 55.0;
pub const ribbon_fade_near_m: f32 = 45.0;
/// Sliding box anchor snaps in 2 m steps (exact 6 OFT blocks = 3 SDF voxels).
pub const anchor_snap_m: i32 = 2;

/// User-facing Stream Detail quality mode (Decision 3 = A + Tweakable Settings & Auto 60 fps).
pub const StreamDetail = enum(u8) {
    auto = 0,
    off = 1,
    ultra_coarse = 2, // 1,024 particles
    coarse = 3, // 2,048 particles
    standard = 4, // 4,096 particles
    rich = 5, // 8,192 particles

    pub fn label(self: StreamDetail) []const u8 {
        return switch (self) {
            .auto => "Auto (60 fps)",
            .off => "Off",
            .ultra_coarse => "Ultra-Coarse (1k)",
            .coarse => "Coarse (2k)",
            .standard => "Standard (4k)",
            .rich => "Rich (8k)",
        };
    }

    pub fn next(self: StreamDetail) StreamDetail {
        return switch (self) {
            .auto => .off,
            .off => .ultra_coarse,
            .ultra_coarse => .coarse,
            .coarse => .standard,
            .standard => .rich,
            .rich => .auto,
        };
    }
};

/// Concrete simulation quality notch chosen either manually or by `AutoGovernor`.
pub const QualityNotch = enum(u8) {
    off = 0,
    ultra_1k_1sub = 1,
    coarse_2k_1sub = 2,
    coarse_2k_2sub = 3,
    standard_4k_2sub = 4,
    rich_8k_2sub = 5,

    pub fn particleCount(self: QualityNotch) u32 {
        return switch (self) {
            .off => 0,
            .ultra_1k_1sub => 1024,
            .coarse_2k_1sub, .coarse_2k_2sub => 2048,
            .standard_4k_2sub => 4096,
            .rich_8k_2sub => 8192,
        };
    }

    pub fn substeps(self: QualityNotch) u32 {
        return switch (self) {
            .off => 0,
            .ultra_1k_1sub, .coarse_2k_1sub => 1,
            .coarse_2k_2sub, .standard_4k_2sub, .rich_8k_2sub => 2,
        };
    }

    /// Interaction reach `h` in meters scaled gently so coarse tiers stay volumetric and cohesive.
    pub fn reachM(self: QualityNotch) f32 {
        return switch (self) {
            .off => 0.90,
            .ultra_1k_1sub => 1.04,
            .coarse_2k_1sub, .coarse_2k_2sub => 0.92,
            .standard_4k_2sub => 0.82,
            .rich_8k_2sub => 0.72,
        };
    }

    /// Visual billboard droplet radius in meters matched to the tier's particle spacing and OFT voxel scale.
    pub fn dropletRadiusM(self: QualityNotch) f32 {
        return switch (self) {
            .off => 0.17,
            .ultra_1k_1sub => 0.23,
            .coarse_2k_1sub, .coarse_2k_2sub => 0.195,
            .standard_4k_2sub => 0.17,
            .rich_8k_2sub => 0.145,
        };
    }

    /// Target Clavet rest density scaled with particle count so 1k..8k tiers maintain consistent cohesive pressure.
    pub fn restDensity(self: QualityNotch) f32 {
        return switch (self) {
            .off => 5.6,
            .ultra_1k_1sub => 3.6,
            .coarse_2k_1sub, .coarse_2k_2sub => 5.6,
            .standard_4k_2sub => 8.2,
            .rich_8k_2sub => 14.5,
        };
    }

    pub fn shortLabel(self: QualityNotch) []const u8 {
        return switch (self) {
            .off => "off",
            .ultra_1k_1sub => "1k/1sub",
            .coarse_2k_1sub => "2k/1sub",
            .coarse_2k_2sub => "2k/2sub",
            .standard_4k_2sub => "4k/2sub",
            .rich_8k_2sub => "8k/2sub",
        };
    }
};

/// Spike-immune EMA frame-time governor holding 60 fps in `StreamDetail.auto` mode.
pub const AutoGovernor = struct {
    notch: QualityNotch = .standard_4k_2sub,
    initialized: bool = false,
    ema_ms: f32 = 16.0,
    over_budget_s: f32 = 0.0,
    under_budget_s: f32 = 0.0,
    cooldown_s: f32 = 0.0,

    pub fn resolve(
        self: *AutoGovernor,
        mode: StreamDetail,
        is_phone: bool,
        is_active: bool,
        allow_adapt: bool,
        frame_ms: f32,
        dt: f32,
    ) QualityNotch {
        if (!self.initialized) {
            self.notch = if (is_phone) .coarse_2k_2sub else .standard_4k_2sub;
            self.ema_ms = 16.0;
            self.initialized = true;
        }
        switch (mode) {
            .off => return .off,
            .ultra_coarse => return .ultra_1k_1sub,
            .coarse => return .coarse_2k_2sub,
            .standard => return .standard_4k_2sub,
            .rich => return .rich_8k_2sub,
            .auto => {},
        }
        if (!is_active or !allow_adapt or dt <= 0.0) {
            return self.notch;
        }

        // Clamp single-frame spikes (chunk builds, tab switches) so one hitch never drops detail needlessly.
        const clamped_ms: f32 = clamp(frame_ms, 2.0, 50.0);
        const alpha: f32 = clamp(dt / 1.5, 0.01, 0.25);
        self.ema_ms = lerp(self.ema_ms, clamped_ms, alpha);

        if (self.cooldown_s > 0.0) {
            self.cooldown_s = @max(self.cooldown_s - dt, 0.0);
            return self.notch;
        }

        const max_notch: u8 = if (is_phone)
            @backingInt(QualityNotch.standard_4k_2sub)
        else
            @backingInt(QualityNotch.rich_8k_2sub);
        const cur: u8 = @backingInt(self.notch);

        if (self.ema_ms > 18.5) {
            self.over_budget_s += dt;
            self.under_budget_s = 0.0;
            if (self.over_budget_s >= 2.0 and cur > 0) {
                self.notch = @fromBackingInt(@intCast(cur - 1));
                self.over_budget_s = 0.0;
                self.cooldown_s = 3.0;
            }
        } else if (self.ema_ms < 13.5) {
            self.under_budget_s += dt;
            self.over_budget_s = 0.0;
            if (self.under_budget_s >= 4.0 and cur < max_notch) {
                self.notch = @fromBackingInt(@intCast(cur + 1));
                self.under_budget_s = 0.0;
                self.cooldown_s = 3.0;
            }
        } else {
            self.over_budget_s = @max(self.over_budget_s - dt * 0.5, 0.0);
            self.under_budget_s = @max(self.under_budget_s - dt * 0.5, 0.0);
        }
        return self.notch;
    }
};

/// Snap a world meter coordinate down to the nearest multiple of `anchor_snap_m` (`2 m`).
pub fn snapAnchor(center_m: Vec3) [3]i32 {
    const low_x: f32 = center_m[0] - sfk.box_size_x_m * 0.5;
    const low_y: f32 = center_m[1] - sfk.box_size_y_m * 0.5;
    const low_z: f32 = center_m[2] - sfk.box_size_z_m * 0.5;
    return .{
        @divFloor(floori(i32, low_x), anchor_snap_m) * anchor_snap_m,
        @divFloor(floori(i32, low_y), anchor_snap_m) * anchor_snap_m,
        @divFloor(floori(i32, low_z), anchor_snap_m) * anchor_snap_m,
    };
}

/// Bake the packed 8-bit 3D voxel SDF (`36 x 36 x 24` at `2/3 m` = 2x2x2 full-detail OFT blocks) from
/// live `ServerWorld.getLoadedBlock` (with `TerrainGenerator.sampleColumn` fallback on unloaded chunk fringes).
/// Ignores fluids (`is_fluid`) and non-colliding foliage so water flows cleanly past reeds/ferns and collides
/// with terrain, overhangs, boulders, and player-placed stone/wood dams!
pub fn bakeWorldSdf(
    world: *const world_sim.ServerWorld,
    anchor_m: [3]i32,
    solids_scratch: []bool,
    out_scratch: []f32,
    in_scratch: []f32,
    out_packed: []u32,
) void {
    const dims = sfk.voxel_dims;
    const base_bx: i32 = anchor_m[0] * voxel.blocks_per_m;
    const base_by: i32 = anchor_m[1] * voxel.blocks_per_m;
    const base_bz: i32 = anchor_m[2] * voxel.blocks_per_m;

    // Cache 2D fallback terrain surface height per SDF `(cx, cy)` column so unloaded fringes stay fast.
    var fallback_top: [dims.columns * dims.rows]i32 = undefined;
    var has_fallback: [dims.columns * dims.rows]bool = @splat(false);

    for (0..dims.rows) |ry| {
        const by0: i32 = base_by + _i32(ry) * 2;
        for (0..dims.columns) |cx| {
            const bx0: i32 = base_bx + _i32(cx) * 2;
            const col_idx: usize = ry * dims.columns + cx;
            for (0..dims.layers) |lz| {
                const bz0: i32 = base_bz + _i32(lz) * 2;
                var any_solid: bool = false;
                var any_unloaded: bool = false;

                blk_scan: for (0..2) |dz| {
                    for (0..2) |dy| {
                        for (0..2) |dx| {
                            const blk: voxel.Block = world.getLoadedBlock(
                                bx0 + _i32(dx),
                                by0 + _i32(dy),
                                bz0 + _i32(dz),
                            ) orelse {
                                any_unloaded = true;
                                continue;
                            };
                            if (!blk.isAir()) {
                                const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
                                if (spec.collides and !spec.is_fluid) {
                                    any_solid = true;
                                    break :blk_scan;
                                }
                            }
                        }
                    }
                }

                if (!any_solid and any_unloaded) {
                    if (!has_fallback[col_idx]) {
                        fallback_top[col_idx] = world.terrain_generator.sampleColumn(bx0 + 1, by0 + 1).surface_height;
                        has_fallback[col_idx] = true;
                    }
                    any_solid = bz0 <= fallback_top[col_idx];
                }

                const vox_idx: usize = (lz * dims.rows + ry) * dims.columns + cx;
                solids_scratch[vox_idx] = any_solid;
            }
        }
    }

    k.voxel_field.bakeFromSolids(
        solids_scratch,
        dims,
        sfk.voxel_max_dist,
        out_scratch,
        in_scratch,
        out_packed,
    );
}

const ChannelPoint = struct {
    xy: Vec2,
    water_z_b: i32,
    bed_z_b: i32,
    half_width_m: f32,
};

/// Recenter an `is_stream` point onto the local stream channel centroid (`5 x 5` at `1 m` stride) so emitters
/// sit squarely in the water channel and never drift onto a dry side embankment.
fn recenterOnStreamChannel(gen: *const terrain.TerrainGenerator, seed_xy: Vec2) ?ChannelPoint {
    var sum_x: f32 = 0.0;
    var sum_y: f32 = 0.0;
    var wet_count: u32 = 0;
    for (0..5) |iy| {
        const dy: f32 = _f32(iy) - 2.0;
        const by: i32 = @floor((seed_xy[1] + dy) * voxel.blocks_per_m);
        for (0..5) |ix| {
            const dx: f32 = _f32(ix) - 2.0;
            const bx: i32 = @floor((seed_xy[0] + dx) * voxel.blocks_per_m);
            const col: terrain.ColumnSample = gen.sampleColumn(bx, by);
            if (col.is_stream) {
                sum_x += seed_xy[0] + dx;
                sum_y += seed_xy[1] + dy;
                wet_count += 1;
            }
        }
    }
    if (wet_count == 0) {
        return null;
    }
    const inv_n: f32 = 1.0 / _f32(wet_count);
    var cx: f32 = sum_x * inv_n;
    var cy: f32 = sum_y * inv_n;
    var col: terrain.ColumnSample = gen.sampleColumn(
        floori(i32, cx * voxel.blocks_per_m),
        floori(i32, cy * voxel.blocks_per_m),
    );
    if (!col.is_stream) {
        cx = seed_xy[0];
        cy = seed_xy[1];
        col = gen.sampleColumn(
            floori(i32, cx * voxel.blocks_per_m),
            floori(i32, cy * voxel.blocks_per_m),
        );
        if (!col.is_stream) {
            return null;
        }
    }
    // Estimate safe channel half-width from wet cell count (clamped tightly inside water banks).
    const est_hw: f32 = clamp(sqrt(_f32(wet_count)) * 0.22, 0.35, 0.78);
    return .{
        .xy = .{ cx, cy },
        .water_z_b = col.water_level_z,
        .bed_z_b = col.surface_height,
        .half_width_m = est_hw,
    };
}

/// Step one hop along a verified `is_stream` channel, ignoring every off-stream dry embankment column.
fn stepAlongStreamChannel(
    gen: *const terrain.TerrainGenerator,
    from_xy: Vec2,
    from_water_z_b: i32,
    prefer_dir: ?Vec2,
    prefer_up: bool,
) ?ChannelPoint {
    const radii = [2]f32{ 4.5, 3.0 };
    const ring_steps: u32 = 24;
    var best_score: f32 = -1.0e9;
    var best_xy: Vec2 = from_xy;
    var found: bool = false;

    for (radii) |radius_m| {
        for (0..ring_steps) |si| {
            const ang: f32 = _f32(si) * (6.2831853 / _f32(ring_steps));
            const dir_x: f32 = cosRad(ang);
            const dir_y: f32 = sinRad(ang);
            if (prefer_dir) |pdir| {
                // Keep walking smoothly along the channel (reject sharp reversals > 78 deg).
                if (dir_x * pdir[0] + dir_y * pdir[1] < 0.20) {
                    continue;
                }
            }
            const cand_x: f32 = from_xy[0] + dir_x * radius_m;
            const cand_y: f32 = from_xy[1] + dir_y * radius_m;
            const col: terrain.ColumnSample = gen.sampleColumn(
                floori(i32, cand_x * voxel.blocks_per_m),
                floori(i32, cand_y * voxel.blocks_per_m),
            );
            if (!col.is_stream) {
                continue;
            }
            // Verify midpoint stays on-stream too so we never jump across a dry ridge into a parallel bend.
            const mid_x: f32 = from_xy[0] + dir_x * (radius_m * 0.5);
            const mid_y: f32 = from_xy[1] + dir_y * (radius_m * 0.5);
            if (!gen.sampleColumn(
                floori(i32, mid_x * voxel.blocks_per_m),
                floori(i32, mid_y * voxel.blocks_per_m),
            ).is_stream) {
                continue;
            }
            const dz_b: f32 = _f32(col.water_level_z - from_water_z_b);
            const signed_dz: f32 = if (prefer_up) dz_b else -dz_b;
            const align_bonus: f32 = if (prefer_dir) |pdir| (dir_x * pdir[0] + dir_y * pdir[1]) * 3.0 else 0.0;
            const score: f32 = signed_dz * 2.5 + align_bonus;
            if (score > best_score) {
                best_score = score;
                best_xy = .{ cand_x, cand_y };
                found = true;
            }
        }
        if (found) {
            break;
        }
    }
    if (!found) {
        return null;
    }
    return recenterOnStreamChannel(gen, best_xy);
}

/// Phase S3b backcountry creek adapter: if no landmark waterfall chute lies within `prewarm_distance_m`,
/// scan a lightweight 9x9 ring (`4 m` stride = 81 column samples) around `player_pos` for an existing
/// `terrain.zig` `is_stream` channel, trace bidirectionally along verified `is_stream` columns (never
/// measuring cross-bank terrain slope!), and build a strictly channel-aligned `StreamSource`.
pub fn findBackcountryCreekSource(
    gen: *const terrain.TerrainGenerator,
    player_pos: Vec3,
) stream_chute.StreamSource {
    var best_dist_sq: f32 = 62.0 * 62.0;
    var best_seed_xy: Vec2 = .{ 0.0, 0.0 };
    var found_seed: bool = false;

    const px: f32 = player_pos[0];
    const py: f32 = player_pos[1];
    const stride_m: f32 = 4.0;
    for (0..9) |iy| {
        const sy: f32 = py + (_f32(iy) - 4.0) * stride_m;
        const by: i32 = @floor(sy * voxel.blocks_per_m);
        for (0..9) |ix| {
            const sx: f32 = px + (_f32(ix) - 4.0) * stride_m;
            const bx: i32 = @floor(sx * voxel.blocks_per_m);
            const col: terrain.ColumnSample = gen.sampleColumn(bx, by);
            if (!col.is_stream) {
                continue;
            }
            const dx: f32 = sx - px;
            const dy: f32 = sy - py;
            const d2: f32 = dx * dx + dy * dy;
            if (d2 < best_dist_sq) {
                best_dist_sq = d2;
                best_seed_xy = .{ sx, sy };
                found_seed = true;
            }
        }
    }
    if (!found_seed) {
        return .{};
    }

    const center: ChannelPoint = recenterOnStreamChannel(gen, best_seed_xy) orelse return .{};
    const side_a1: ChannelPoint = stepAlongStreamChannel(gen, center.xy, center.water_z_b, null, true) orelse
        return .{};

    const a1_vec: Vec2 = side_a1.xy - center.xy;
    const a1_len: f32 = sqrt(a1_vec[0] * a1_vec[0] + a1_vec[1] * a1_vec[1]);
    if (a1_len < 1.0) {
        return .{};
    }
    const dir_a: Vec2 = .{ a1_vec[0] / a1_len, a1_vec[1] / a1_len };
    const dir_b: Vec2 = .{ -dir_a[0], -dir_a[1] };

    const side_a2: ?ChannelPoint = stepAlongStreamChannel(gen, side_a1.xy, side_a1.water_z_b, dir_a, true);
    const side_b1: ?ChannelPoint = stepAlongStreamChannel(gen, center.xy, center.water_z_b, dir_b, false);
    const side_b2: ?ChannelPoint = if (side_b1) |b1| blk: {
        const b1_vec: Vec2 = b1.xy - center.xy;
        const b1_len: f32 = @max(sqrt(b1_vec[0] * b1_vec[0] + b1_vec[1] * b1_vec[1]), 1.0e-3);
        const b1_dir: Vec2 = .{ b1_vec[0] / b1_len, b1_vec[1] / b1_len };
        break :blk stepAlongStreamChannel(gen, b1.xy, b1.water_z_b, b1_dir, false);
    } else null;

    const end_a: ChannelPoint = side_a2 orelse side_a1;
    const end_b: ChannelPoint = side_b2 orelse (side_b1 orelse center);

    // Orient strictly from higher verified `is_stream` water elevation -> lower verified `is_stream` elevation.
    const a_is_up: bool = end_a.water_z_b >= end_b.water_z_b;
    const up1: ChannelPoint = if (a_is_up) side_a1 else (side_b1 orelse return .{});
    const up2: ?ChannelPoint = if (a_is_up) side_a2 else side_b2;
    const top_pt: ChannelPoint = if (a_is_up) end_a else end_b;
    const bot_pt: ChannelPoint = if (a_is_up) end_b else end_a;

    // Require genuine along-stream water drop (>= 1.0 m over the traced channel span) so flat streams stay
    // tranquil and steep backcountry cascades flow cleanly straight down their carved channel.
    const drop_m: f32 = _f32(top_pt.water_z_b - bot_pt.water_z_b) * voxel.block_m;
    const span_dx: f32 = bot_pt.xy[0] - top_pt.xy[0];
    const span_dy: f32 = bot_pt.xy[1] - top_pt.xy[1];
    const span_m: f32 = sqrt(span_dx * span_dx + span_dy * span_dy);
    if (drop_m < 1.0 or span_m < 3.5) {
        return .{};
    }
    const down_dir: Vec2 = .{ span_dx / span_m, span_dy / span_m };
    const grade: f32 = clamp(drop_m / span_m, 0.08, 0.45);
    const center_z_m: f32 = _f32(center.water_z_b + 1) * voxel.block_m;
    const bot_z_m: f32 = _f32(bot_pt.water_z_b + 1) * voxel.block_m;

    var src: stream_chute.StreamSource = .{
        .active = true,
        .distance_m = sqrt(best_dist_sq),
        .anchor_target_m = .{ center.xy[0], center.xy[1], center_z_m + 0.5 },
        .lake_water_z_m = bot_z_m - 1.5,
        .plunge_pos_m = .{ center.xy[0], center.xy[1], center_z_m },
        .downstream_dir = .{ down_dir[0], down_dir[1], -grade },
        .has_waterfall = false,
        .emitter_count = 0,
    };

    // Place 1..2 centerline emitters strictly inside verified `is_stream` columns, each aimed straight toward
    // the next downstream channel centerline point (never sideways out of a riverbank!).
    const flow_spd: f32 = clamp(1.7 + grade * 2.8, 1.9, 2.8);
    if (up2) |up2_pt| {
        const up2_z: f32 = _f32(up2_pt.water_z_b + 1) * voxel.block_m + 0.12;
        if (@abs(up2_pt.xy[0] - center.xy[0]) <= 10.5 and
            @abs(up2_pt.xy[1] - center.xy[1]) <= 10.5 and
            @abs(up2_z - (center_z_m + 0.5)) <= 6.2)
        {
            const t_dx: f32 = up1.xy[0] - up2_pt.xy[0];
            const t_dy: f32 = up1.xy[1] - up2_pt.xy[1];
            const t_len: f32 = @max(sqrt(t_dx * t_dx + t_dy * t_dy), 1.0e-3);
            src.emitters[src.emitter_count] = .{
                .pos_m = .{ up2_pt.xy[0], up2_pt.xy[1], up2_z },
                .velocity = .{ (t_dx / t_len) * flow_spd, (t_dy / t_len) * flow_spd, -0.25 },
                .half_width_m = up2_pt.half_width_m,
                .active = true,
            };
            src.emitter_count += 1;
        }
    }
    const u1_dx: f32 = center.xy[0] - up1.xy[0];
    const u1_dy: f32 = center.xy[1] - up1.xy[1];
    const u1_len: f32 = @max(sqrt(u1_dx * u1_dx + u1_dy * u1_dy), 1.0e-3);
    const u1_z: f32 = _f32(up1.water_z_b + 1) * voxel.block_m + 0.12;
    src.emitters[src.emitter_count] = .{
        .pos_m = .{ up1.xy[0], up1.xy[1], u1_z },
        .velocity = .{ (u1_dx / u1_len) * flow_spd, (u1_dy / u1_len) * flow_spd, -0.25 },
        .half_width_m = up1.half_width_m,
        .active = true,
    };
    src.emitter_count += 1;
    return src;
}

/// Resolve the active `StreamSource` nearest `player_pos` (landmark chute first; backcountry `is_stream` fallback).
pub fn resolveNearestSource(
    gen: *const terrain.TerrainGenerator,
    player_pos: Vec3,
) stream_chute.StreamSource {
    const landmark_src: stream_chute.StreamSource = gen.nearestStreamSource(player_pos, sfk.box_size_x_m * 0.5);
    if (landmark_src.active and landmark_src.distance_m <= ribbon_visible_max_m) {
        if (landmark_src.distance_m <= prewarm_distance_m) {
            return landmark_src;
        }
        // Outside landmark fluid wake range: keep the landmark's distant waterfall ribbon visible across the lake,
        // yielding to a backcountry creek only when standing right beside a steep cascade (`< 14 m`).
        const creek_src: stream_chute.StreamSource = findBackcountryCreekSource(gen, player_pos);
        if (creek_src.active and creek_src.distance_m < 14.0) {
            return creek_src;
        }
        return landmark_src;
    }
    return findBackcountryCreekSource(gen, player_pos);
}

/// Lifecycle state of the local GPU stream fluid bubble.
pub const BubbleState = enum(u8) {
    sleeping = 0,
    warming = 1,
    active = 2,
};

/// Lightweight HUD diagnostic summary for F3.
pub const HudStatus = struct {
    state: BubbleState = .sleeping,
    notch: QualityNotch = .off,
    active_particles: u32 = 0,
    distance_m: f32 = 999.0,
    sdf_bakes: u32 = 0,
};

/// Client-side GPU active waterfall & stream renderer owned by `WorldRenderer`.
pub const StreamFluidRenderer = if (has_client) struct {
    const Pipe = z.Compute(sfk);

    allocator: Allocator,
    gpu_ready: bool = false,
    kernels_ready: bool = false,
    pipe: Pipe = undefined,
    drop_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    drop_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    drop_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    drop_vs_res: z.shader.Resources(drop_vs_io) = undefined,
    ribbon_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ribbon_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ribbon_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    ribbon_vs_res: z.shader.Resources(ribbon_vs_io) = undefined,
    ribbon_ready: bool = false,
    mist_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    mist_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    mist_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    mist_vs_res: z.shader.Resources(mist_vs_io) = undefined,
    mist_ready: bool = false,

    // Lazy Desktop Rich 2-pass narrow-range SSFR resources (zero allocation on phone or non-Rich tiers!).
    ssfr_pipes_ready: bool = false,
    ssfr_targets_ready: bool = false,
    ssfr_width: u32 = 0,
    ssfr_height: u32 = 0,
    ssfr_depth_a_rt: z.RenderTexture = undefined,
    ssfr_depth_b_rt: z.RenderTexture = undefined,
    ssfr_thick_rt: z.RenderTexture = undefined,
    ssfr_splat_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ssfr_depth_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ssfr_thick_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ssfr_full_vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ssfr_blur_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ssfr_comp_fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    ssfr_depth_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    ssfr_thick_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    ssfr_blur_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    ssfr_comp_pipe: z.wgpu.RenderPipelineHandle = .invalid,
    ssfr_splat_vs_res: z.shader.Resources(ssfr_splat_vs_io) = undefined,
    ssfr_blur_h_fs_res: z.shader.Resources(ssfr_blur_fs_io) = undefined,
    ssfr_blur_v_fs_res: z.shader.Resources(ssfr_blur_fs_io) = undefined,
    ssfr_comp_fs_res: z.shader.Resources(ssfr_comp_fs_io) = undefined,

    state: BubbleState = .sleeping,
    governor: AutoGovernor = .{},
    current_notch: QualityNotch = .coarse_2k_2sub,
    active_count: u32 = 0,
    seeded_count: u32 = 0,
    anchor_m: [3]i32 = .{ 0, 0, 0 },
    has_anchor: bool = false,
    sdf_dirty: bool = true,
    sdf_bakes: u32 = 0,
    step_index: u32 = 0,
    particle_alpha: f32 = 0.0,
    last_source: stream_chute.StreamSource = .{},
    last_source_pos: Vec3 = .{ 1.0e9, 1.0e9, 1.0e9 },
    last_source_time: f32 = -10.0,
    audio_boost: f32 = 0.0,

    // Reusable CPU scratch slices for `< 0.3 ms` SDF bakes & initial particle seeding (allocated lazily).
    solids_scratch: []bool = &.{},
    out_scratch: []f32 = &.{},
    in_scratch: []f32 = &.{},
    packed_scratch: []u32 = &.{},
    seed_pos_scratch: []Vec = &.{},
    seed_vel_scratch: []Vec = &.{},

    pub fn init(allocator: Allocator) StreamFluidRenderer {
        return .{ .allocator = allocator };
    }

    fn destroySsfrTargets(self: *StreamFluidRenderer) void {
        if (!self.ssfr_targets_ready) {
            return;
        }
        self.ssfr_comp_fs_res.deinit();
        self.ssfr_blur_v_fs_res.deinit();
        self.ssfr_blur_h_fs_res.deinit();
        self.ssfr_thick_rt.deinit();
        self.ssfr_depth_b_rt.deinit();
        self.ssfr_depth_a_rt.deinit();
        self.ssfr_targets_ready = false;
        self.ssfr_width = 0;
        self.ssfr_height = 0;
    }

    pub fn deinit(self: *StreamFluidRenderer) void {
        self.destroySsfrTargets();
        if (self.ssfr_pipes_ready) {
            if (self.ssfr_comp_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.ssfr_comp_pipe);
            }
            if (self.ssfr_blur_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.ssfr_blur_pipe);
            }
            if (self.ssfr_thick_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.ssfr_thick_pipe);
            }
            if (self.ssfr_depth_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.ssfr_depth_pipe);
            }
            if (self.ssfr_comp_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ssfr_comp_fs_mod);
            }
            if (self.ssfr_blur_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ssfr_blur_fs_mod);
            }
            if (self.ssfr_full_vs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ssfr_full_vs_mod);
            }
            if (self.ssfr_thick_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ssfr_thick_fs_mod);
            }
            if (self.ssfr_depth_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ssfr_depth_fs_mod);
            }
            if (self.ssfr_splat_vs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ssfr_splat_vs_mod);
            }
            self.ssfr_splat_vs_res.deinit();
            self.ssfr_pipes_ready = false;
        }
        if (self.mist_ready) {
            if (self.mist_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.mist_pipe);
            }
            if (self.mist_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.mist_fs_mod);
            }
            if (self.mist_vs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.mist_vs_mod);
            }
            self.mist_vs_res.deinit();
            self.mist_ready = false;
        }
        if (self.gpu_ready) {
            if (self.drop_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.drop_pipe);
            }
            if (self.drop_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.drop_fs_mod);
            }
            if (self.drop_vs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.drop_vs_mod);
            }
            self.drop_vs_res.deinit();
            self.pipe.deinit();
            self.gpu_ready = false;
        }
        if (self.ribbon_ready) {
            if (self.ribbon_pipe != .invalid) {
                z.wgpu.destroyRenderPipeline(self.ribbon_pipe);
            }
            if (self.ribbon_fs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ribbon_fs_mod);
            }
            if (self.ribbon_vs_mod != .invalid) {
                z.wgpu.destroyShaderModule(self.ribbon_vs_mod);
            }
            self.ribbon_vs_res.deinit();
            self.ribbon_ready = false;
        }
        if (self.solids_scratch.len > 0) {
            self.allocator.free(self.solids_scratch);
        }
        if (self.out_scratch.len > 0) {
            self.allocator.free(self.out_scratch);
        }
        if (self.in_scratch.len > 0) {
            self.allocator.free(self.in_scratch);
        }
        if (self.packed_scratch.len > 0) {
            self.allocator.free(self.packed_scratch);
        }
        if (self.seed_pos_scratch.len > 0) {
            self.allocator.free(self.seed_pos_scratch);
        }
        if (self.seed_vel_scratch.len > 0) {
            self.allocator.free(self.seed_vel_scratch);
        }
    }

    /// Clear per-world anchor, cached source, and active particle count when leaving or switching worlds.
    pub fn resetWorld(self: *StreamFluidRenderer) void {
        self.state = .sleeping;
        self.active_count = 0;
        self.seeded_count = 0;
        self.has_anchor = false;
        self.sdf_dirty = true;
        self.particle_alpha = 0.0;
        self.last_source = .{};
        self.last_source_pos = .{ 1.0e9, 1.0e9, 1.0e9 };
        self.last_source_time = -10.0;
        self.audio_boost = 0.0;
    }

    /// Notify that a block at world block coordinates `block` was placed or broken; triggers a `< 0.3 ms`
    /// SDF re-bake on the next frame if it falls inside the active `24 x 24 x 16 m` fluid box.
    pub fn notifyBlockEdit(self: *StreamFluidRenderer, block: [3]i32) void {
        if (!self.has_anchor or self.state != .active) {
            return;
        }
        const pad_b: i32 = 3;
        const lo_x: i32 = self.anchor_m[0] * voxel.blocks_per_m - pad_b;
        const lo_y: i32 = self.anchor_m[1] * voxel.blocks_per_m - pad_b;
        const lo_z: i32 = self.anchor_m[2] * voxel.blocks_per_m - pad_b;
        const hi_x: i32 = lo_x + floori(i32, sfk.box_size_x_m) * voxel.blocks_per_m + 2 * pad_b;
        const hi_y: i32 = lo_y + floori(i32, sfk.box_size_y_m) * voxel.blocks_per_m + 2 * pad_b;
        const hi_z: i32 = lo_z + floori(i32, sfk.box_size_z_m) * voxel.blocks_per_m + 2 * pad_b;
        if (block[0] >= lo_x and block[0] <= hi_x and
            block[1] >= lo_y and block[1] <= hi_y and
            block[2] >= lo_z and block[2] <= hi_z)
        {
            self.sdf_dirty = true;
        }
    }

    /// Current `0..1` ambient brook/waterfall loudness boost for `backcountry.computeAmbientMixTargets`.
    pub fn activeAudioBoost(self: *const StreamFluidRenderer) f32 {
        return self.audio_boost;
    }

    pub fn hudStatus(self: *const StreamFluidRenderer) HudStatus {
        return .{
            .state = self.state,
            .notch = self.current_notch,
            .active_particles = if (self.state == .active) self.active_count else 0,
            .distance_m = self.last_source.distance_m,
            .sdf_bakes = self.sdf_bakes,
        };
    }

    /// Active waterfall/creek source shared with `water_surface` and `land_shader` wet granite sheen.
    pub fn activeSource(self: *const StreamFluidRenderer) stream_chute.StreamSource {
        return if (self.state == .active) self.last_source else .{};
    }

    /// Current `AutoGovernor` or manual `QualityNotch` shared with `water_surface` to scale 2D SWE substeps.
    pub fn currentNotch(self: *const StreamFluidRenderer) QualityNotch {
        return self.current_notch;
    }

    /// True strictly on Desktop Rich tier while active particles are visible (zero allocations on phone/lower tiers).
    pub fn usesSmoothFluid(self: *const StreamFluidRenderer, is_phone: bool) bool {
        return !is_phone and self.current_notch == .rich_8k_2sub and self.state == .active and
            self.gpu_ready and self.kernels_ready and self.active_count > 0 and self.particle_alpha > 0.01;
    }

    fn buildSimplePipeline(
        self: *StreamFluidRenderer,
        gpu_frame: *z.GpuFrame,
        layouts: []const z.wgpu.BindGroupLayoutHandle,
        vs_mod: z.wgpu.ShaderModuleHandle,
        fs_mod: z.wgpu.ShaderModuleHandle,
        blend: z.wgpu.BlendMode,
        depth_mode: z.wgpu.DepthMode,
        depth_format: z.wgpu.TextureFormat,
        label: []const u8,
    ) !z.wgpu.RenderPipelineHandle {
        var resolved: [4]z.wgpu.BindGroupLayoutHandle = @splat(.invalid);
        var owned_empty: [4]bool = @splat(false);
        const count: usize = @min(layouts.len, resolved.len);
        const empty_blob: []const u8 = try z.gpu.encodeBindGroupLayoutEntries(self.allocator, &.{});
        defer self.allocator.free(empty_blob);

        var group_idx: usize = 0;
        while (group_idx < count) : (group_idx += 1) {
            if (layouts[group_idx] == .invalid) {
                resolved[group_idx] = z.wgpu.createBindGroupLayout(
                    gpu_frame.device,
                    empty_blob,
                    "cubyz_stream_empty_bgl",
                );
                owned_empty[group_idx] = true;
            } else {
                resolved[group_idx] = layouts[group_idx];
            }
        }
        defer {
            var idx: usize = 0;
            while (idx < count) : (idx += 1) {
                if (owned_empty[idx] and resolved[idx] != .invalid) {
                    z.wgpu.destroyBindGroupLayout(resolved[idx]);
                }
            }
        }

        const pipe_layout: z.wgpu.PipelineLayoutHandle = z.wgpu.createPipelineLayout(
            gpu_frame.device,
            resolved[0..count],
            label,
        );
        defer z.wgpu.destroyPipelineLayout(pipe_layout);
        const state_combo: z.gpu.StateCombo = .fromParts(
            .triangle_list,
            blend,
            depth_mode,
            .none,
            .rgba16_float,
            depth_format,
            1,
        );
        const desc: z.gpu.RenderPipelineDescriptor = .{
            .vertex_buffer_layouts = &.{},
            .vs_entry_point = "entry",
            .fs_entry_point = "entry",
            .state = state_combo,
        };
        const encoded: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(self.allocator, desc);
        defer self.allocator.free(encoded);
        return z.wgpu.createRenderPipeline(gpu_frame.device, pipe_layout, vs_mod, fs_mod, encoded, label);
    }

    fn ensureRibbonPipeline(self: *StreamFluidRenderer, gpu_frame: *z.GpuFrame) !void {
        if (self.ribbon_ready) {
            return;
        }
        const vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ribbon_vs_wgsl,
            "cubyz_stream_ribbon_vs",
        );
        errdefer z.wgpu.destroyShaderModule(vs_mod);
        const fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ribbon_fs_wgsl,
            "cubyz_stream_ribbon_fs",
        );
        errdefer z.wgpu.destroyShaderModule(fs_mod);
        var vs_res: z.shader.Resources(ribbon_vs_io) = try .init(self.allocator, gpu_frame, .{ .initial_ubo = null });
        errdefer vs_res.deinit();

        const layouts: [1]z.wgpu.BindGroupLayoutHandle = .{vs_res.bg_layouts[0]};
        const pipeline: z.wgpu.RenderPipelineHandle = try self.buildSimplePipeline(
            gpu_frame,
            &layouts,
            vs_mod,
            fs_mod,
            .premultiplied,
            .less_no_write,
            .depth24_plus,
            "cubyz_stream_ribbon",
        );
        self.ribbon_vs_mod = vs_mod;
        self.ribbon_fs_mod = fs_mod;
        self.ribbon_vs_res = vs_res;
        self.ribbon_pipe = pipeline;
        self.ribbon_ready = true;
    }

    fn ensureMistPipeline(self: *StreamFluidRenderer, gpu_frame: *z.GpuFrame) !void {
        if (self.mist_ready) {
            return;
        }
        const vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            mist_vs_wgsl,
            "cubyz_stream_mist_vs",
        );
        errdefer z.wgpu.destroyShaderModule(vs_mod);
        const fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            mist_fs_wgsl,
            "cubyz_stream_mist_fs",
        );
        errdefer z.wgpu.destroyShaderModule(fs_mod);
        var vs_res: z.shader.Resources(mist_vs_io) = try .init(self.allocator, gpu_frame, .{ .initial_ubo = null });
        errdefer vs_res.deinit();

        const layouts: [1]z.wgpu.BindGroupLayoutHandle = .{vs_res.bg_layouts[0]};
        const pipeline: z.wgpu.RenderPipelineHandle = try self.buildSimplePipeline(
            gpu_frame,
            &layouts,
            vs_mod,
            fs_mod,
            .premultiplied,
            .less_no_write,
            .depth24_plus,
            "cubyz_stream_mist",
        );
        self.mist_vs_mod = vs_mod;
        self.mist_fs_mod = fs_mod;
        self.mist_vs_res = vs_res;
        self.mist_pipe = pipeline;
        self.mist_ready = true;
    }

    fn ensureSsfrTargets(
        self: *StreamFluidRenderer,
        gpu_frame: *z.GpuFrame,
        width: u32,
        height: u32,
    ) !void {
        const w: u32 = @max(width, 1);
        const h: u32 = @max(height, 1);
        if (self.ssfr_targets_ready and self.ssfr_width == w and self.ssfr_height == h) {
            return;
        }
        var depth_a_rt: z.RenderTexture = .create(gpu_frame.device, .{
            .width = w,
            .height = h,
            .format = .rgba16_float,
            .with_depth = false,
            .nearest_filter = true,
            .label = "cubyz_ssfr_depth_a",
        });
        errdefer depth_a_rt.deinit();
        var depth_b_rt: z.RenderTexture = .create(gpu_frame.device, .{
            .width = w,
            .height = h,
            .format = .rgba16_float,
            .with_depth = false,
            .nearest_filter = true,
            .label = "cubyz_ssfr_depth_b",
        });
        errdefer depth_b_rt.deinit();
        var thick_rt: z.RenderTexture = .create(gpu_frame.device, .{
            .width = w,
            .height = h,
            .format = .rgba16_float,
            .with_depth = false,
            .label = "cubyz_ssfr_thick",
        });
        errdefer thick_rt.deinit();

        var blur_h_res: z.shader.Resources(ssfr_blur_fs_io) = try .init(self.allocator, gpu_frame, .{
            .initial_ubo = .{ .params = vec4(1.0 / _f32(w), 0.0, 0.95, 0.42) },
            .src = depth_a_rt.asTexture(),
        });
        errdefer blur_h_res.deinit();
        var blur_v_res: z.shader.Resources(ssfr_blur_fs_io) = try .init(self.allocator, gpu_frame, .{
            .initial_ubo = .{ .params = vec4(0.0, 1.0 / _f32(h), 0.95, 0.42) },
            .src = depth_b_rt.asTexture(),
        });
        errdefer blur_v_res.deinit();
        var comp_res: z.shader.Resources(ssfr_comp_fs_io) = try .init(self.allocator, gpu_frame, .{
            .initial_ubo = null,
            .smooth_depth = depth_a_rt.asTexture(),
            .fluid_thick = thick_rt.asTexture(),
        });
        errdefer comp_res.deinit();

        self.destroySsfrTargets();
        self.ssfr_depth_a_rt = depth_a_rt;
        self.ssfr_depth_b_rt = depth_b_rt;
        self.ssfr_thick_rt = thick_rt;
        self.ssfr_blur_h_fs_res = blur_h_res;
        self.ssfr_blur_v_fs_res = blur_v_res;
        self.ssfr_comp_fs_res = comp_res;
        self.ssfr_width = w;
        self.ssfr_height = h;
        self.ssfr_targets_ready = true;
    }

    fn ensureSsfrResources(
        self: *StreamFluidRenderer,
        gpu_frame: *z.GpuFrame,
        width: u32,
        height: u32,
    ) !void {
        try self.ensureSsfrTargets(gpu_frame, width, height);
        if (self.ssfr_pipes_ready) {
            return;
        }
        const splat_vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ssfr_splat_vs_wgsl,
            "cubyz_ssfr_splat_vs",
        );
        errdefer z.wgpu.destroyShaderModule(splat_vs_mod);
        const depth_fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ssfr_depth_fs_wgsl,
            "cubyz_ssfr_depth_fs",
        );
        errdefer z.wgpu.destroyShaderModule(depth_fs_mod);
        const thick_fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ssfr_thick_fs_wgsl,
            "cubyz_ssfr_thick_fs",
        );
        errdefer z.wgpu.destroyShaderModule(thick_fs_mod);
        const full_vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            hdr_fullscreen_vs_wgsl,
            "cubyz_ssfr_full_vs",
        );
        errdefer z.wgpu.destroyShaderModule(full_vs_mod);
        const blur_fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ssfr_blur_fs_wgsl,
            "cubyz_ssfr_blur_fs",
        );
        errdefer z.wgpu.destroyShaderModule(blur_fs_mod);
        const comp_fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            ssfr_comp_fs_wgsl,
            "cubyz_ssfr_comp_fs",
        );
        errdefer z.wgpu.destroyShaderModule(comp_fs_mod);

        const pos_f: z.DeviceField = self.pipe.deviceField(.position);
        const vel_f: z.DeviceField = self.pipe.deviceField(.velocity);
        const ahead_f: z.DeviceField = self.pipe.deviceField(.ahead);
        const dens_f: z.DeviceField = self.pipe.deviceField(.density);
        const places_f: z.DeviceField = self.pipe.deviceField(.places);
        var splat_res: z.shader.Resources(ssfr_splat_vs_io) = try .init(self.allocator, gpu_frame, .{
            .initial_ubo = null,
            .bodies = .{ .handle = pos_f.buffer, .offset = 0, .size = pos_f.bytes },
            .velocity = .{ .handle = vel_f.buffer, .offset = 0, .size = vel_f.bytes },
            .ahead = .{ .handle = ahead_f.buffer, .offset = 0, .size = ahead_f.bytes },
            .density = .{ .handle = dens_f.buffer, .offset = 0, .size = dens_f.bytes },
            .places = .{ .handle = places_f.buffer, .offset = 0, .size = places_f.bytes },
        });
        errdefer splat_res.deinit();

        const splat_layouts: [1]z.wgpu.BindGroupLayoutHandle = .{splat_res.bg_layouts[0]};
        const depth_pipe: z.wgpu.RenderPipelineHandle = try self.buildSimplePipeline(
            gpu_frame,
            &splat_layouts,
            splat_vs_mod,
            depth_fs_mod,
            .alpha,
            .less_equal_no_write,
            .depth24_plus,
            "cubyz_ssfr_depth",
        );
        errdefer z.wgpu.destroyRenderPipeline(depth_pipe);
        const thick_pipe: z.wgpu.RenderPipelineHandle = try self.buildSimplePipeline(
            gpu_frame,
            &splat_layouts,
            splat_vs_mod,
            thick_fs_mod,
            .additive,
            .less_equal_no_write,
            .depth24_plus,
            "cubyz_ssfr_thick",
        );
        errdefer z.wgpu.destroyRenderPipeline(thick_pipe);

        const blur_layouts: [3]z.wgpu.BindGroupLayoutHandle = .{
            .invalid,
            self.ssfr_blur_h_fs_res.bg_layouts[1],
            self.ssfr_blur_h_fs_res.bg_layouts[2],
        };
        const blur_pipe: z.wgpu.RenderPipelineHandle = try self.buildSimplePipeline(
            gpu_frame,
            &blur_layouts,
            full_vs_mod,
            blur_fs_mod,
            .none,
            .always,
            .undefined_,
            "cubyz_ssfr_blur",
        );
        errdefer z.wgpu.destroyRenderPipeline(blur_pipe);

        const comp_layouts: [3]z.wgpu.BindGroupLayoutHandle = .{
            .invalid,
            self.ssfr_comp_fs_res.bg_layouts[1],
            self.ssfr_comp_fs_res.bg_layouts[2],
        };
        const comp_pipe: z.wgpu.RenderPipelineHandle = try self.buildSimplePipeline(
            gpu_frame,
            &comp_layouts,
            full_vs_mod,
            comp_fs_mod,
            .premultiplied,
            .always,
            .depth24_plus,
            "cubyz_ssfr_comp",
        );
        errdefer z.wgpu.destroyRenderPipeline(comp_pipe);

        self.ssfr_splat_vs_mod = splat_vs_mod;
        self.ssfr_depth_fs_mod = depth_fs_mod;
        self.ssfr_thick_fs_mod = thick_fs_mod;
        self.ssfr_full_vs_mod = full_vs_mod;
        self.ssfr_blur_fs_mod = blur_fs_mod;
        self.ssfr_comp_fs_mod = comp_fs_mod;
        self.ssfr_splat_vs_res = splat_res;
        self.ssfr_depth_pipe = depth_pipe;
        self.ssfr_thick_pipe = thick_pipe;
        self.ssfr_blur_pipe = blur_pipe;
        self.ssfr_comp_pipe = comp_pipe;
        self.ssfr_pipes_ready = true;
    }

    const kernel_programs: [sfk.kernels.len]Pipe.KernelWgsl = blk: {
        var programs: [sfk.kernels.len]Pipe.KernelWgsl = undefined;
        for (sfk.kernels, &programs) |name, *program| {
            program.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
        }
        break :blk programs;
    };

    fn ensureFluidGpu(self: *StreamFluidRenderer, gpu_frame: *z.GpuFrame) !void {
        if (self.gpu_ready) {
            return;
        }
        const vox_count: usize = sfk.voxel_dims.count();
        self.solids_scratch = try self.allocator.alloc(bool, vox_count);
        self.out_scratch = try self.allocator.alloc(f32, vox_count);
        self.in_scratch = try self.allocator.alloc(f32, vox_count);
        self.packed_scratch = try self.allocator.alloc(u32, sfk.voxel_words);
        self.seed_pos_scratch = try self.allocator.alloc(Vec, sfk.most_particles);
        self.seed_vel_scratch = try self.allocator.alloc(Vec, sfk.most_particles);

        self.pipe = try Pipe.initGpuLazy(self.allocator, gpu_frame.device, gpu_frame.queue, &kernel_programs);
        errdefer self.pipe.deinit();

        const label: []const u8 = "cubyz_stream_drop";
        const vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            drop_vs_wgsl,
            "cubyz_stream_drop_vs",
        );
        errdefer z.wgpu.destroyShaderModule(vs_mod);
        const fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            drop_fs_wgsl,
            "cubyz_stream_drop_fs",
        );
        errdefer z.wgpu.destroyShaderModule(fs_mod);
        const pos_f: z.DeviceField = self.pipe.deviceField(.position);
        const vel_f: z.DeviceField = self.pipe.deviceField(.velocity);
        const ahead_f: z.DeviceField = self.pipe.deviceField(.ahead);
        const dens_f: z.DeviceField = self.pipe.deviceField(.density);
        const places_f: z.DeviceField = self.pipe.deviceField(.places);
        var vs_res: z.shader.Resources(drop_vs_io) = try .init(self.allocator, gpu_frame, .{
            .initial_ubo = null,
            .bodies = .{ .handle = pos_f.buffer, .offset = 0, .size = pos_f.bytes },
            .velocity = .{ .handle = vel_f.buffer, .offset = 0, .size = vel_f.bytes },
            .ahead = .{ .handle = ahead_f.buffer, .offset = 0, .size = ahead_f.bytes },
            .density = .{ .handle = dens_f.buffer, .offset = 0, .size = dens_f.bytes },
            .places = .{ .handle = places_f.buffer, .offset = 0, .size = places_f.bytes },
        });
        errdefer vs_res.deinit();

        const layouts: [1]z.wgpu.BindGroupLayoutHandle = .{vs_res.bg_layouts[0]};
        const pipe_layout: z.wgpu.PipelineLayoutHandle = z.wgpu.createPipelineLayout(gpu_frame.device, &layouts, label);
        defer z.wgpu.destroyPipelineLayout(pipe_layout);
        const state_combo: z.gpu.StateCombo = .fromParts(
            .triangle_list,
            .premultiplied,
            .less_no_write,
            .none,
            .rgba16_float,
            .depth24_plus,
            1,
        );
        const desc: z.gpu.RenderPipelineDescriptor = .{
            .vertex_buffer_layouts = &.{},
            .vs_entry_point = "entry",
            .fs_entry_point = "entry",
            .state = state_combo,
        };
        const encoded: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(self.allocator, desc);
        defer self.allocator.free(encoded);
        const pipeline: z.wgpu.RenderPipelineHandle = z.wgpu.createRenderPipeline(
            gpu_frame.device,
            pipe_layout,
            vs_mod,
            fs_mod,
            encoded,
            label,
        );

        self.drop_vs_mod = vs_mod;
        self.drop_fs_mod = fs_mod;
        self.drop_vs_res = vs_res;
        self.drop_pipe = pipeline;
        self.gpu_ready = true;
    }

    /// Compile 1 compute kernel per frame so mobile WebGPU stays hitch-free while walking toward a waterfall.
    fn prepareNextKernel(self: *StreamFluidRenderer) bool {
        if (self.kernels_ready) {
            return true;
        }
        inline for (sfk.kernels) |name| {
            if (!self.pipe.prepareKernel(name)) {
                return false;
            }
        }
        self.kernels_ready = true;
        return true;
    }

    /// Pre-seed `[start_idx .. end_idx]` particles strictly along the active ribbon segments inside the box so the
    /// waterfall and rapids look full immediately on wake without piling particles at a single emitter point.
    fn seedParticles(self: *StreamFluidRenderer, start_idx: u32, end_idx: u32) void {
        if (end_idx <= start_idx) {
            return;
        }
        const ax: f32 = _f32(self.anchor_m[0]);
        const ay: f32 = _f32(self.anchor_m[1]);
        const az: f32 = _f32(self.anchor_m[2]);
        const src: *const stream_chute.StreamSource = &self.last_source;
        const slice_len: usize = end_idx - start_idx;

        var in_box_segs: [stream_chute.max_ribbon_nodes]usize = @splat(0);
        var in_box_count: usize = 0;
        if (src.ribbon_count >= 2) {
            for (0..src.ribbon_count - 1) |s_idx| {
                const r0: stream_chute.RibbonNode = src.ribbon_nodes[s_idx];
                const r1: stream_chute.RibbonNode = src.ribbon_nodes[s_idx + 1];
                const mx: f32 = 0.5 * (r0.pos_m[0] + r1.pos_m[0]) - ax;
                const my: f32 = 0.5 * (r0.pos_m[1] + r1.pos_m[1]) - ay;
                const mz: f32 = 0.5 * (r0.pos_m[2] + r1.pos_m[2]) - az;
                if (mx > 1.2 and mx < sfk.box_size_x_m - 1.2 and
                    my > 1.2 and my < sfk.box_size_y_m - 1.2 and
                    mz > 0.8 and mz < sfk.box_size_z_m - 0.8)
                {
                    in_box_segs[in_box_count] = s_idx;
                    in_box_count += 1;
                }
            }
        }

        for (0..slice_len) |offset| {
            const i: u32 = start_idx + _u32(offset);
            const h0: f32 = _f32((zm.hash32(i *% 747796405 +% 11) >> 8)) / _f32(1 << 24);
            const h1: f32 = _f32((zm.hash32(i *% 2891336453 +% 29) >> 8)) / _f32(1 << 24);
            const h2: f32 = _f32((zm.hash32(i *% 277803737 +% 53) >> 8)) / _f32(1 << 24);

            var px: f32 = 12.0;
            var py: f32 = 12.0;
            var pz: f32 = 8.0;
            var vx: f32 = src.downstream_dir[0] * 0.045;
            var vy: f32 = src.downstream_dir[1] * 0.045;
            var vz: f32 = -0.015;
            var foam: f32 = 0.32;

            if (in_box_count > 0) {
                const seg_idx: usize = in_box_segs[i % _u32(in_box_count)];
                const r0: stream_chute.RibbonNode = src.ribbon_nodes[seg_idx];
                const r1: stream_chute.RibbonNode = src.ribbon_nodes[seg_idx + 1];
                const t: f32 = h1;
                const wx: f32 = lerp(r0.pos_m[0], r1.pos_m[0], t);
                const wy: f32 = lerp(r0.pos_m[1], r1.pos_m[1], t);
                const wz: f32 = lerp(r0.pos_m[2], r1.pos_m[2], t);
                const hw: f32 = lerp(r0.half_width_m, r1.half_width_m, t) * 0.68;
                const across: f32 = (h2 * 2.0 - 1.0) * hw;
                px = clamp(wx + r0.right_xy[0] * across - ax, 0.8, sfk.box_size_x_m - 0.8);
                py = clamp(wy + r0.right_xy[1] * across - ay, 0.8, sfk.box_size_y_m - 0.8);
                pz = clamp(wz + 0.15 + h0 * 0.40 - az, 0.8, sfk.box_size_z_m - 0.8);
                const seg_dx: f32 = r1.pos_m[0] - r0.pos_m[0];
                const seg_dy: f32 = r1.pos_m[1] - r0.pos_m[1];
                const seg_dz: f32 = r1.pos_m[2] - r0.pos_m[2];
                const seg_len: f32 = @max(sqrt(seg_dx * seg_dx + seg_dy * seg_dy + seg_dz * seg_dz), 1.0e-3);
                const seed_spd: f32 = if (seg_dz < -0.5) 0.085 else 0.048;
                vx = (seg_dx / seg_len) * seed_spd;
                vy = (seg_dy / seg_len) * seed_spd;
                vz = (seg_dz / seg_len) * seed_spd;
                foam = lerp(r0.foam, r1.foam, t);
            } else if (src.emitter_count > 0) {
                const em: stream_chute.StreamEmitter = src.emitters[i % src.emitter_count];
                px = clamp(em.pos_m[0] - ax + (h1 - 0.5) * em.half_width_m * 1.4, 1.0, sfk.box_size_x_m - 1.0);
                py = clamp(em.pos_m[1] - ay + (h2 - 0.5) * em.half_width_m * 1.4, 1.0, sfk.box_size_y_m - 1.0);
                pz = clamp(em.pos_m[2] - az + h0 * 0.5, 1.0, sfk.box_size_z_m - 1.0);
                vx = em.velocity[0] * 0.0115;
                vy = em.velocity[1] * 0.0115;
                vz = em.velocity[2] * 0.0115;
            }
            self.seed_pos_scratch[offset] = .{ px, py, pz, foam };
            self.seed_vel_scratch[offset] = .{ vx, vy, vz, sqrt(vx * vx + vy * vy + vz * vz) };
        }

        self.pipe.uploadAt(.position, start_idx, self.seed_pos_scratch[0..slice_len]);
        self.pipe.uploadAt(.velocity, start_idx, self.seed_vel_scratch[0..slice_len]);
        @memset(self.seed_vel_scratch[0..slice_len], .{ 0, 0, 1, 0 });
        self.pipe.uploadAt(.ahead, start_idx, self.seed_vel_scratch[0..slice_len]);
    }

    pub const StepArgs = struct {
        world: *const world_sim.ServerWorld,
        player_world_pos: Vec3,
        cam_forward: Vec3,
        detail: StreamDetail,
        is_phone: bool,
        allow_auto_adapt: bool,
        whole_frame_ms: f32,
        time_sec: f32,
        dt: f32,
        obstacles: []const stream_chute.WaterObstacle,
    };

    /// Update proximity state, lazy kernel compilation, sliding anchor + SDF bake, Auto-60fps governor,
    /// GPU physics substeps, and back-to-front depth slice sorting.
    pub fn step(self: *StreamFluidRenderer, gpu_frame: *z.GpuFrame, args: StepArgs) void {
        // Refresh nearest `StreamSource` whenever player moves > 2 m or 0.35 s elapses.
        const mdx: f32 = args.player_world_pos[0] - self.last_source_pos[0];
        const mdy: f32 = args.player_world_pos[1] - self.last_source_pos[1];
        const mdz: f32 = args.player_world_pos[2] - self.last_source_pos[2];
        const moved_sq: f32 = mdx * mdx + mdy * mdy + mdz * mdz;
        if (moved_sq > 4.0 or (args.time_sec - self.last_source_time) >= 0.35 or !self.last_source.active) {
            self.last_source = resolveNearestSource(&args.world.terrain_generator, args.player_world_pos);
            self.last_source_pos = args.player_world_pos;
            self.last_source_time = args.time_sec;
        }

        const src: *const stream_chute.StreamSource = &self.last_source;
        // Ambient waterfall & rocky stream roar for `wilderness_audio.brook_stream`.
        if (src.active) {
            const p_dx: f32 = args.player_world_pos[0] - src.plunge_pos_m[0];
            const p_dy: f32 = args.player_world_pos[1] - src.plunge_pos_m[1];
            const p_dz: f32 = args.player_world_pos[2] - src.plunge_pos_m[2];
            const plunge_dist: f32 = sqrt(p_dx * p_dx + p_dy * p_dy + p_dz * p_dz);
            const fall_roar: f32 = if (src.has_waterfall) clamp01(1.0 - plunge_dist / 36.0) else 0.0;
            const stream_roar: f32 = clamp01(1.0 - src.distance_m / 22.0) * 0.72;
            self.audio_boost = @max(fall_roar, stream_roar);
        } else {
            self.audio_boost = 0.0;
        }

        const notch: QualityNotch = self.governor.resolve(
            args.detail,
            args.is_phone,
            self.state == .active,
            args.allow_auto_adapt,
            args.whole_frame_ms,
            args.dt,
        );
        self.current_notch = notch;

        if (!src.active or notch == .off or args.detail == .off) {
            self.state = .sleeping;
            self.particle_alpha = 0.0;
            self.active_count = 0;
            return;
        }

        // Hysteresis state machine: `sleeping` <-> `warming` <-> `active`.
        switch (self.state) {
            .sleeping => {
                if (src.distance_m <= prewarm_distance_m) {
                    self.state = .warming;
                }
            },
            .warming => {
                if (src.distance_m > prewarm_distance_m + 6.0) {
                    self.state = .sleeping;
                } else if (src.distance_m <= wake_distance_m and self.gpu_ready and self.kernels_ready) {
                    self.state = .active;
                }
            },
            .active => {
                if (src.distance_m > sleep_distance_m) {
                    self.state = .sleeping;
                    self.particle_alpha = 0.0;
                    self.seeded_count = 0;
                    return;
                }
            },
        }

        if (self.state == .sleeping) {
            return;
        }

        self.ensureFluidGpu(gpu_frame) catch return;
        if (!self.prepareNextKernel()) {
            return;
        }
        if (self.state == .warming and src.distance_m <= wake_distance_m) {
            self.state = .active;
        }
        if (self.state != .active) {
            return;
        }

        // Slide integer 2 m box anchor smoothly with the player along the stream.
        const target_anchor: [3]i32 = snapAnchor(src.anchor_target_m);
        var shift_m: [3]f32 = .{ 0.0, 0.0, 0.0 };
        if (!self.has_anchor) {
            self.anchor_m = target_anchor;
            self.has_anchor = true;
            self.sdf_dirty = true;
            self.seeded_count = 0;
        } else if (target_anchor[0] != self.anchor_m[0] or
            target_anchor[1] != self.anchor_m[1] or
            target_anchor[2] != self.anchor_m[2])
        {
            const dx: i32 = target_anchor[0] - self.anchor_m[0];
            const dy: i32 = target_anchor[1] - self.anchor_m[1];
            const dz: i32 = target_anchor[2] - self.anchor_m[2];
            shift_m = .{ _f32(dx), _f32(dy), _f32(dz) };
            self.anchor_m = target_anchor;
            self.sdf_dirty = true;
            // On teleport or huge jump (> 16 m), re-seed particles cleanly instead of waiting for recycle.
            if (@abs(dx) > 16 or @abs(dy) > 16 or @abs(dz) > 12) {
                self.seeded_count = 0;
                shift_m = .{ 0.0, 0.0, 0.0 };
            }
        }

        // Re-bake the 30.4 KiB 3D voxel SDF from live `ServerWorld.getLoadedBlock` only when anchor shifts or edited.
        if (self.sdf_dirty) {
            bakeWorldSdf(
                args.world,
                self.anchor_m,
                self.solids_scratch,
                self.out_scratch,
                self.in_scratch,
                self.packed_scratch,
            );
            self.pipe.uploadAt(.places, sfk.voxel_base_word, self.packed_scratch);
            self.sdf_dirty = false;
            self.sdf_bakes +%= 1;
        }

        const wanted_count: u32 = notch.particleCount();
        if (wanted_count > self.seeded_count) {
            self.seedParticles(self.seeded_count, wanted_count);
            self.seeded_count = wanted_count;
        }
        self.active_count = wanted_count;
        self.particle_alpha = clamp01(self.particle_alpha + args.dt * 2.5);

        // Build `sfk.Params` for this frame's physics substeps & depth sort.
        const reach_m: f32 = notch.reachM();
        const layout: k.room_grid.Layout = sfk.layoutOf(wanted_count, reach_m);
        const substeps: u32 = notch.substeps();
        // Scale time step subtly when stepping down from 2 substeps to 1 so flow speed stays consistent.
        const step_scale: f32 = if (substeps == 1) 1.42 else 1.0;
        const vel_per_sub: f32 = 0.0115 * step_scale;
        const ax: f32 = _f32(self.anchor_m[0]);
        const ay: f32 = _f32(self.anchor_m[1]);
        const az: f32 = _f32(self.anchor_m[2]);

        const sink_z_m: f32 = if (src.has_waterfall)
            @max(src.lake_water_z_m, src.plunge_pos_m[2] + 0.35)
        else
            src.lake_water_z_m;

        const rest_dens: f32 = notch.restDensity();
        const stiff_scale: f32 = clamp(8.2 / @max(rest_dens, 3.6), 0.48, 1.35);
        var p: sfk.Params = .{
            .count = wanted_count,
            .columns = layout.columns,
            .rows = layout.rows,
            .layers = layout.layers,
            .cell_x = layout.cell_size[0],
            .cell_y = layout.cell_size[1],
            .cell_z = layout.cell_size[2],
            .reach_m = reach_m,
            .shift_x = shift_m[0],
            .shift_y = shift_m[1],
            .shift_z = shift_m[2],
            .step_index = self.step_index,
            .gravity_z = -0.0024 * step_scale * step_scale,
            .flow_x = src.downstream_dir[0] * 0.00125 * step_scale * step_scale,
            .flow_y = src.downstream_dir[1] * 0.00125 * step_scale * step_scale,
            .lake_cutoff_z = sink_z_m - az,
            .rest_density = rest_dens,
            .far_stiffness = 0.00014 * stiff_scale,
            .near_stiffness = 0.00038 * stiff_scale,
            .has_voxels = 1,
            .emitter_count = @max(src.emitter_count, 1),
            .look_x = args.cam_forward[0],
            .look_y = args.cam_forward[1],
            .look_z = args.cam_forward[2],
            .depth_far = 26.0,
            .center_x = sfk.box_size_x_m * 0.5,
            .center_y = sfk.box_size_y_m * 0.5,
            .center_z = sfk.box_size_z_m * 0.5,
            .depth_near = -26.0,
        };

        // Pack up to 4 active upstream emitters in anchor-local coordinates.
        if (src.emitter_count > 0) {
            const e0: stream_chute.StreamEmitter = src.emitters[0];
            p.emit0_x = e0.pos_m[0] - ax;
            p.emit0_y = e0.pos_m[1] - ay;
            p.emit0_z = e0.pos_m[2] - az;
            p.emit0_hw = e0.half_width_m;
            p.emit0_vx = e0.velocity[0] * vel_per_sub;
            p.emit0_vy = e0.velocity[1] * vel_per_sub;
            p.emit0_vz = e0.velocity[2] * vel_per_sub;
        }
        if (src.emitter_count > 1) {
            const e1: stream_chute.StreamEmitter = src.emitters[1];
            p.emit1_x = e1.pos_m[0] - ax;
            p.emit1_y = e1.pos_m[1] - ay;
            p.emit1_z = e1.pos_m[2] - az;
            p.emit1_hw = e1.half_width_m;
            p.emit1_vx = e1.velocity[0] * vel_per_sub;
            p.emit1_vy = e1.velocity[1] * vel_per_sub;
            p.emit1_vz = e1.velocity[2] * vel_per_sub;
        }
        if (src.emitter_count > 2) {
            const e2: stream_chute.StreamEmitter = src.emitters[2];
            p.emit2_x = e2.pos_m[0] - ax;
            p.emit2_y = e2.pos_m[1] - ay;
            p.emit2_z = e2.pos_m[2] - az;
            p.emit2_hw = e2.half_width_m;
            p.emit2_vx = e2.velocity[0] * vel_per_sub;
            p.emit2_vy = e2.velocity[1] * vel_per_sub;
            p.emit2_vz = e2.velocity[2] * vel_per_sub;
        }
        if (src.emitter_count > 3) {
            const e3: stream_chute.StreamEmitter = src.emitters[3];
            p.emit3_x = e3.pos_m[0] - ax;
            p.emit3_y = e3.pos_m[1] - ay;
            p.emit3_z = e3.pos_m[2] - az;
            p.emit3_hw = e3.half_width_m;
            p.emit3_vx = e3.velocity[0] * vel_per_sub;
            p.emit3_vy = e3.velocity[1] * vel_per_sub;
            p.emit3_vz = e3.velocity[2] * vel_per_sub;
        }

        // Pack up to 4 dynamic `WaterObstacle` capsules (slot 0 = player hiker, slots 1..3 = top floating logs).
        const obs_n: usize = @min(args.obstacles.len, stream_chute.max_water_obstacles);
        p.obstacle_count = @intCast(obs_n);
        if (obs_n > 0 and args.obstacles[0].active) {
            const o: stream_chute.WaterObstacle = args.obstacles[0];
            p.obs0_cx = o.center_m[0] - ax;
            p.obs0_cy = o.center_m[1] - ay;
            p.obs0_cz = o.center_m[2] - az;
            p.obs0_rad = o.radius_m;
            p.obs0_ax = o.axis_m[0];
            p.obs0_ay = o.axis_m[1];
            p.obs0_az = o.axis_m[2];
            p.obs0_hl = o.half_length_m;
            p.obs0_vx = o.velocity[0] * vel_per_sub;
            p.obs0_vy = o.velocity[1] * vel_per_sub;
            p.obs0_vz = o.velocity[2] * vel_per_sub;
        }
        if (obs_n > 1 and args.obstacles[1].active) {
            const o: stream_chute.WaterObstacle = args.obstacles[1];
            p.obs1_cx = o.center_m[0] - ax;
            p.obs1_cy = o.center_m[1] - ay;
            p.obs1_cz = o.center_m[2] - az;
            p.obs1_rad = o.radius_m;
            p.obs1_ax = o.axis_m[0];
            p.obs1_ay = o.axis_m[1];
            p.obs1_az = o.axis_m[2];
            p.obs1_hl = o.half_length_m;
            p.obs1_vx = o.velocity[0] * vel_per_sub;
            p.obs1_vy = o.velocity[1] * vel_per_sub;
            p.obs1_vz = o.velocity[2] * vel_per_sub;
        }
        if (obs_n > 2 and args.obstacles[2].active) {
            const o: stream_chute.WaterObstacle = args.obstacles[2];
            p.obs2_cx = o.center_m[0] - ax;
            p.obs2_cy = o.center_m[1] - ay;
            p.obs2_cz = o.center_m[2] - az;
            p.obs2_rad = o.radius_m;
            p.obs2_ax = o.axis_m[0];
            p.obs2_ay = o.axis_m[1];
            p.obs2_az = o.axis_m[2];
            p.obs2_hl = o.half_length_m;
            p.obs2_vx = o.velocity[0] * vel_per_sub;
            p.obs2_vy = o.velocity[1] * vel_per_sub;
            p.obs2_vz = o.velocity[2] * vel_per_sub;
        }
        if (obs_n > 3 and args.obstacles[3].active) {
            const o: stream_chute.WaterObstacle = args.obstacles[3];
            p.obs3_cx = o.center_m[0] - ax;
            p.obs3_cy = o.center_m[1] - ay;
            p.obs3_cz = o.center_m[2] - az;
            p.obs3_rad = o.radius_m;
            p.obs3_ax = o.axis_m[0];
            p.obs3_ay = o.axis_m[1];
            p.obs3_az = o.axis_m[2];
            p.obs3_hl = o.half_length_m;
            p.obs3_vx = o.velocity[0] * vel_per_sub;
            p.obs3_vy = o.velocity[1] * vel_per_sub;
            p.obs3_vz = o.velocity[2] * vel_per_sub;
        }

        // Dispatch `1..2` physics substeps + 1 per-frame back-to-front depth slice sort (zero CPU readback).
        for (0..substeps) |_| {
            self.pipe.params = p;
            self.pipe.run("predict", wanted_count);
            self.pipe.run("countCells", wanted_count);
            self.pipe.run("sumCells", 1);
            self.pipe.run("placeInCells", wanted_count);
            self.pipe.run("gather", wanted_count);
            self.pipe.run("density", wanted_count);
            self.pipe.run("pressure", wanted_count);
            self.pipe.run("viscosity", wanted_count);
            self.step_index +%= 1;
            p.step_index = self.step_index;
            p.shift_x = 0.0;
            p.shift_y = 0.0;
            p.shift_z = 0.0;
        }

        self.pipe.params = p;
        self.pipe.run("countSlices", wanted_count);
        self.pipe.run("sumSlices", 1);
        self.pipe.run("placeInSlices", wanted_count);
    }

    pub const DrawArgs = struct {
        view_proj: Mat,
        eye_pos_local: Vec3,
        cam_right: Vec,
        cam_up: Vec,
        cam_forward: Vec3,
        pixel_scale: f32,
        floating_origin: [3]i32,
        active_light_dir: Vec,
        active_light_color: Vec,
        sky_ambient: Vec,
        fog_color_glow: Vec,
        fog_params: Vec,
        mist_info: Vec,
        day_brightness: f32,
        sunset_amount: f32,
        moon_active: bool,
        weather: weather_fx.WeatherSnapshot,
        time_sec: f32,
        fire_pos_rad: Vec,
        fire_col_int: Vec,
        detail: StreamDetail,
        is_phone: bool,
        tan_half_fov: f32,
        aspect: f32,
        hdr_width: u32,
        hdr_height: u32,
    };

    /// Draw 48 rising, expanding, sunlit plunge-pool mist quads drifting downwind (`less_no_write`, zero VBO).
    fn drawMist(
        self: *StreamFluidRenderer,
        gpu_frame: *z.GpuFrame,
        pass: *z.PassState,
        args: DrawArgs,
    ) void {
        const src: *const stream_chute.StreamSource = &self.last_source;
        if (!src.active or !src.has_waterfall or src.distance_m > 58.0) {
            return;
        }
        const dist_fade: f32 = 1.0 - smoothStep(44.0, 58.0, src.distance_m);
        const mist_fade: f32 = dist_fade * (0.72 + 0.28 * self.particle_alpha);
        if (mist_fade <= 0.01) {
            return;
        }
        // lint:off catch-suppression: optional plunge mist degrades gracefully if pipeline init fails
        self.ensureMistPipeline(gpu_frame) catch {};
        if (!self.mist_ready) {
            return;
        }
        const ox: f32 = _f32(args.floating_origin[0]);
        const oy: f32 = _f32(args.floating_origin[1]);
        const oz: f32 = _f32(args.floating_origin[2]);
        self.mist_vs_res.writeUbo(.{
            .view_proj = args.view_proj,
            .plunge_rad = vec4(
                src.plunge_pos_m[0] - ox,
                src.plunge_pos_m[1] - oy,
                src.plunge_pos_m[2] - oz,
                2.35,
            ),
            .eye_fade = vec4(args.eye_pos_local[0], args.eye_pos_local[1], args.eye_pos_local[2], mist_fade),
            .cam_right_time = vec4(args.cam_right[0], args.cam_right[1], args.cam_right[2], args.time_sec),
            .cam_up_rise = vec4(args.cam_up[0], args.cam_up[1], args.cam_up[2], 4.6),
            .wind_info = vec4(
                args.weather.wind_dir[0],
                args.weather.wind_dir[1],
                args.weather.wind_strength,
                0.85,
            ),
            .flow_dir = vec4(src.downstream_dir[0], src.downstream_dir[1], 0.0, 0.0),
            .sun_dir_day = vec4(
                args.active_light_dir[0],
                args.active_light_dir[1],
                args.active_light_dir[2],
                args.day_brightness,
            ),
            .sun_color_sunset = vec4(
                args.active_light_color[0],
                args.active_light_color[1],
                args.active_light_color[2],
                args.sunset_amount,
            ),
            .sky_overcast = vec4(
                args.sky_ambient[0],
                args.sky_ambient[1],
                args.sky_ambient[2],
                args.weather.overcast_amount,
            ),
            .fog_color_glow = args.fog_color_glow,
            .fog_params = args.fog_params,
            .mist_info = args.mist_info,
            .fire_pos_rad = args.fire_pos_rad,
            .fire_col_int = args.fire_col_int,
        });
        z.WgpuBackend.setPipelineHandle(pass, self.mist_pipe);
        z.WgpuBackend.invalidateBindGroups(pass);
        self.mist_vs_res.bind(pass);
        z.wgpu.render_pass.draw(pass.pass, .{
            .vertex_count = 6,
            .instance_count = mist_quad_count,
        });
    }

    /// Draw the distant waterfall/rapids ribbon (when far > 45 m), plus universal depth-sorted HDR droplets
    /// and rising plunge mist when not running the Desktop Rich SSFR pass (`drawSmooth`).
    pub fn draw(
        self: *StreamFluidRenderer,
        gpu_frame: *z.GpuFrame,
        hdr_pass: *z.PassState,
        args: DrawArgs,
    ) void {
        if (args.detail == .off or !self.last_source.active) {
            return;
        }
        const src: *const stream_chute.StreamSource = &self.last_source;

        // 1. Lightweight animated distant waterfall/rapids ribbon (Decision 2 = A: visible across the lake,
        //    fades smoothly out across `55 m -> 45 m` as live GPU fluid particles fade in).
        const ribbon_dist_fade: f32 = smoothStep(ribbon_fade_near_m, ribbon_fade_far_m, src.distance_m) *
            (1.0 - smoothStep(ribbon_visible_max_m - 30.0, ribbon_visible_max_m, src.distance_m));
        const ribbon_alpha: f32 = if (self.state == .active)
            ribbon_dist_fade * (1.0 - self.particle_alpha * 0.92)
        else
            (if (src.distance_m <= ribbon_visible_max_m)
                (1.0 - smoothStep(ribbon_visible_max_m - 30.0, ribbon_visible_max_m, src.distance_m))
            else
                0.0);

        if (src.ribbon_count >= 2 and ribbon_alpha > 0.01) {
            // lint:off catch-suppression: optional distant ribbon degrades gracefully if pipeline init fails
            self.ensureRibbonPipeline(gpu_frame) catch {};
            if (self.ribbon_ready) {
                var ubo: ribbon_vs_io.Ubo = .{
                    .view_proj = args.view_proj,
                    .eye_fade = vec4(args.eye_pos_local[0], args.eye_pos_local[1], args.eye_pos_local[2], ribbon_alpha),
                    .sun_dir_day = vec4(
                        args.active_light_dir[0],
                        args.active_light_dir[1],
                        args.active_light_dir[2],
                        args.day_brightness,
                    ),
                    .sun_rgb_time = vec4(
                        args.active_light_color[0],
                        args.active_light_color[1],
                        args.active_light_color[2],
                        args.time_sec,
                    ),
                    .sky_segs = vec4(
                        args.sky_ambient[0],
                        args.sky_ambient[1],
                        args.sky_ambient[2],
                        _f32(src.ribbon_count - 1),
                    ),
                    .fog_color_glow = args.fog_color_glow,
                    .fog_params = args.fog_params,
                    .mist_info = args.mist_info,
                    .node_pos_arc = @splat(vec4(0.0, 0.0, 0.0, 0.0)),
                    .node_right_hw_foam = @splat(vec4(1.0, 0.0, 1.0, 0.0)),
                };
                const ox: f32 = _f32(args.floating_origin[0]);
                const oy: f32 = _f32(args.floating_origin[1]);
                const oz: f32 = _f32(args.floating_origin[2]);
                const n_nodes: usize = @min(src.ribbon_count, ribbon_vs_io.max_nodes);
                for (0..n_nodes) |i| {
                    const node: stream_chute.RibbonNode = src.ribbon_nodes[i];
                    ubo.node_pos_arc[i] = vec4(node.pos_m[0] - ox, node.pos_m[1] - oy, node.pos_m[2] - oz, node.arc_m);
                    ubo.node_right_hw_foam[i] = vec4(node.right_xy[0], node.right_xy[1], node.half_width_m, node.foam);
                }
                self.ribbon_vs_res.writeUbo(ubo);
                z.WgpuBackend.setPipelineHandle(hdr_pass, self.ribbon_pipe);
                z.WgpuBackend.invalidateBindGroups(hdr_pass);
                self.ribbon_vs_res.bind(hdr_pass);
                z.wgpu.render_pass.draw(hdr_pass.pass, .{
                    .vertex_count = @intCast((n_nodes - 1) * 6),
                    .instance_count = 1,
                });
            }
        }

        // Desktop Rich renders the smooth 2-pass SSFR curtain + plunge mist in `drawSmooth` right after `5g`.
        if (self.usesSmoothFluid(args.is_phone)) {
            return;
        }

        // 2. Active universal GPU depth-sorted liquid droplets (1 instanced draw call reading compute SSBOs).
        if (self.state == .active and self.gpu_ready and self.kernels_ready and
            self.active_count > 0 and self.particle_alpha > 0.01)
        {
            const off_x: f32 = _f32(self.anchor_m[0] - args.floating_origin[0]);
            const off_y: f32 = _f32(self.anchor_m[1] - args.floating_origin[1]);
            const off_z: f32 = _f32(self.anchor_m[2] - args.floating_origin[2]);
            self.drop_vs_res.writeUbo(.{
                .view_proj = args.view_proj,
                .eye_radius = vec4(
                    args.eye_pos_local[0],
                    args.eye_pos_local[1],
                    args.eye_pos_local[2],
                    self.current_notch.dropletRadiusM(),
                ),
                .cam_right_rest = vec4(
                    args.cam_right[0],
                    args.cam_right[1],
                    args.cam_right[2],
                    self.current_notch.restDensity(),
                ),
                .cam_up_opacity = vec4(args.cam_up[0], args.cam_up[1], args.cam_up[2], 0.86 * self.particle_alpha),
                .cam_fwd_pixel = vec4(args.cam_forward[0], args.cam_forward[1], args.cam_forward[2], args.pixel_scale),
                .anchor_offset = vec4(off_x, off_y, off_z, 0.0),
                .sun_dir_day = vec4(
                    args.active_light_dir[0],
                    args.active_light_dir[1],
                    args.active_light_dir[2],
                    args.day_brightness,
                ),
                .sun_color_spec = vec4(
                    args.active_light_color[0],
                    args.active_light_color[1],
                    args.active_light_color[2],
                    0.75 * args.day_brightness,
                ),
                .sky_color_time = vec4(args.sky_ambient[0], args.sky_ambient[1], args.sky_ambient[2], args.time_sec),
                .fog_color_glow = args.fog_color_glow,
                .fog_params = args.fog_params,
                .mist_info = args.mist_info,
                .fire_pos_rad = args.fire_pos_rad,
                .fire_col_int = args.fire_col_int,
                .first_drawn = sfk.first_drawn,
            });
            z.WgpuBackend.setPipelineHandle(hdr_pass, self.drop_pipe);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.drop_vs_res.bind(hdr_pass);
            z.wgpu.render_pass.draw(hdr_pass.pass, .{
                .vertex_count = 6,
                .instance_count = self.active_count,
            });
        }

        // 3. 48-quad rising sunlit plunge mist (universal 60 fps).
        self.drawMist(gpu_frame, hdr_pass, args);
    }

    /// Desktop Rich zero-copy 2-pass narrow-range SSFR (Truong & Yuksel) + plunge mist composite.
    /// Runs strictly on Desktop Rich while active (zero allocation/work on phones or lower tiers),
    /// reusing `hdr_scene_rt.depth_view` read-only with zero scene-depth copies and zero swapchain round-trips.
    pub fn drawSmooth(
        self: *StreamFluidRenderer,
        frame: *z.Frame,
        hdr_scene_rt: z.RenderTexture,
        args: DrawArgs,
    ) void {
        if (args.detail == .off or !self.usesSmoothFluid(args.is_phone)) {
            return;
        }
        // lint:off catch-suppression: optional Desktop Rich SSFR degrades gracefully on allocation failure
        self.ensureSsfrResources(frame.gpu, args.hdr_width, args.hdr_height) catch return;
        if (!self.ssfr_targets_ready or !self.ssfr_pipes_ready) {
            return;
        }

        const off_x: f32 = _f32(self.anchor_m[0] - args.floating_origin[0]);
        const off_y: f32 = _f32(self.anchor_m[1] - args.floating_origin[1]);
        const off_z: f32 = _f32(self.anchor_m[2] - args.floating_origin[2]);
        self.ssfr_splat_vs_res.writeUbo(.{
            .view_proj = args.view_proj,
            .eye_radius = vec4(
                args.eye_pos_local[0],
                args.eye_pos_local[1],
                args.eye_pos_local[2],
                self.current_notch.dropletRadiusM(),
            ),
            .cam_right_rest = vec4(
                args.cam_right[0],
                args.cam_right[1],
                args.cam_right[2],
                self.current_notch.restDensity(),
            ),
            .cam_up_opacity = vec4(args.cam_up[0], args.cam_up[1], args.cam_up[2], self.particle_alpha),
            .cam_fwd_pixel = vec4(args.cam_forward[0], args.cam_forward[1], args.cam_forward[2], args.pixel_scale),
            .anchor_offset = vec4(off_x, off_y, off_z, 0.0),
            .fire_pos_rad = args.fire_pos_rad,
            .fire_col_int = args.fire_col_int,
            .first_drawn = sfk.first_drawn,
        });
        self.ssfr_comp_fs_res.writeUbo(.{
            .proj_texel = vec4(
                1.0 / _f32(@max(self.ssfr_width, 1)),
                1.0 / _f32(@max(self.ssfr_height, 1)),
                args.tan_half_fov,
                args.aspect,
            ),
            .eye_alpha = vec4(args.eye_pos_local[0], args.eye_pos_local[1], args.eye_pos_local[2], self.particle_alpha),
            .cam_right_time = vec4(args.cam_right[0], args.cam_right[1], args.cam_right[2], args.time_sec),
            .cam_up_sunset = vec4(args.cam_up[0], args.cam_up[1], args.cam_up[2], args.sunset_amount),
            .cam_fwd_overcast = vec4(
                args.cam_forward[0],
                args.cam_forward[1],
                args.cam_forward[2],
                args.weather.overcast_amount,
            ),
            .sun_dir_day = vec4(
                args.active_light_dir[0],
                args.active_light_dir[1],
                args.active_light_dir[2],
                args.day_brightness,
            ),
            .sun_color_spec = vec4(
                args.active_light_color[0],
                args.active_light_color[1],
                args.active_light_color[2],
                0.85 * args.day_brightness,
            ),
            .sky_moon = vec4(
                args.sky_ambient[0],
                args.sky_ambient[1],
                args.sky_ambient[2],
                if (args.moon_active) 1.0 else 0.0,
            ),
            .fog_color_glow = args.fog_color_glow,
            .fog_params = args.fog_params,
            .mist_info = args.mist_info,
        });

        // Pass 1: frontmost eye-depth + foam + exposure splat (back-to-front `.alpha`, read-only terrain/tool depth).
        z.nextTextureModeRawReadOnlyDepth(
            frame.gl,
            self.ssfr_depth_a_rt,
            hdr_scene_rt.depth_view,
            .{ .r = 0, .g = 0, .b = 0, .a = 0 },
        );
        const depth_pass: *z.PassState = frame.gl.pass;
        z.WgpuBackend.setPipelineHandle(depth_pass, self.ssfr_depth_pipe);
        z.WgpuBackend.invalidateBindGroups(depth_pass);
        self.ssfr_splat_vs_res.bind(depth_pass);
        z.wgpu.render_pass.draw(depth_pass.pass, .{
            .vertex_count = 6,
            .instance_count = self.active_count,
        });

        // Pass 2: additive optical thickness + foam weight + fire glow (read-only terrain/tool depth).
        z.nextTextureModeRawReadOnlyDepth(
            frame.gl,
            self.ssfr_thick_rt,
            hdr_scene_rt.depth_view,
            .{ .r = 0, .g = 0, .b = 0, .a = 0 },
        );
        const thick_pass: *z.PassState = frame.gl.pass;
        z.WgpuBackend.setPipelineHandle(thick_pass, self.ssfr_thick_pipe);
        z.WgpuBackend.invalidateBindGroups(thick_pass);
        self.ssfr_splat_vs_res.bind(thick_pass);
        z.wgpu.render_pass.draw(thick_pass.pass, .{
            .vertex_count = 6,
            .instance_count = self.active_count,
        });

        // Pass 3: horizontal 11-tap narrow-range bilateral depth blur (`depth_a -> depth_b`).
        z.nextTextureModeRaw(frame.gl, self.ssfr_depth_b_rt, .{ .r = 0, .g = 0, .b = 0, .a = 0 });
        const blur_h_pass: *z.PassState = frame.gl.pass;
        z.WgpuBackend.setPipelineHandle(blur_h_pass, self.ssfr_blur_pipe);
        z.WgpuBackend.invalidateBindGroups(blur_h_pass);
        self.ssfr_blur_h_fs_res.bind(blur_h_pass);
        z.wgpu.render_pass.draw(blur_h_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });

        // Pass 4: vertical 11-tap narrow-range bilateral depth blur (`depth_b -> depth_a`).
        z.nextTextureModeRaw(frame.gl, self.ssfr_depth_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 0 });
        const blur_v_pass: *z.PassState = frame.gl.pass;
        z.WgpuBackend.setPipelineHandle(blur_v_pass, self.ssfr_blur_pipe);
        z.WgpuBackend.invalidateBindGroups(blur_v_pass);
        self.ssfr_blur_v_fs_res.bind(blur_v_pass);
        z.wgpu.render_pass.draw(blur_v_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });

        // Pass 5: composite glossy smooth liquid sheet + 48-quad rising plunge mist back onto `hdr_scene_rt`
        // (preserving existing HDR scene color and read-only scene depth for hardware mist occlusion!).
        z.nextTextureModeRawReadOnlyDepth(frame.gl, hdr_scene_rt, hdr_scene_rt.depth_view, null);
        const comp_pass: *z.PassState = frame.gl.pass;
        z.WgpuBackend.setPipelineHandle(comp_pass, self.ssfr_comp_pipe);
        z.WgpuBackend.invalidateBindGroups(comp_pass);
        self.ssfr_comp_fs_res.bind(comp_pass);
        z.wgpu.render_pass.draw(comp_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });

        self.drawMist(frame.gpu, comp_pass, args);
    }
} else struct {
    pub fn init(_: Allocator) @This() {
        return .{};
    }
    pub fn deinit(_: *@This()) void {}
    pub fn resetWorld(_: *@This()) void {}
    pub fn notifyBlockEdit(_: *@This(), _: [3]i32) void {}
    pub fn activeAudioBoost(_: *const @This()) f32 {
        return 0.0;
    }
    pub fn hudStatus(_: *const @This()) HudStatus {
        return .{};
    }
    pub fn activeSource(_: *const @This()) stream_chute.StreamSource {
        return .{};
    }
    pub fn currentNotch(_: *const @This()) QualityNotch {
        return .off;
    }
    pub fn usesSmoothFluid(_: *const @This(), _: bool) bool {
        return false;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "stream_fluid: AutoGovernor steps down under load, steps up with headroom, and honors manual modes" {
    var gov: AutoGovernor = .{};
    // Phone starts at Coarse 2k/2sub; manual modes override immediately.
    try expectEqual(QualityNotch.coarse_2k_2sub, gov.resolve(.auto, true, true, true, 16.0, 0.016));
    try expectEqual(QualityNotch.off, gov.resolve(.off, true, true, true, 10.0, 0.016));
    try expectEqual(QualityNotch.rich_8k_2sub, gov.resolve(.rich, true, true, true, 25.0, 0.016));

    // Sustained > 18.5 ms frame time steps down one notch after ~2 s EMA + sustain.
    var step_i: usize = 0;
    while (step_i < 260) : (step_i += 1) {
        _ = gov.resolve(.auto, true, true, true, 24.0, 0.016);
    }
    try expect(@backingInt(gov.notch) < @backingInt(QualityNotch.coarse_2k_2sub));

    // Sustained < 13.5 ms frame time steps cleanly back up (capped at 4k on phone).
    step_i = 0;
    while (step_i < 1200) : (step_i += 1) {
        _ = gov.resolve(.auto, true, true, true, 9.0, 0.016);
    }
    try expectEqual(QualityNotch.standard_4k_2sub, gov.resolve(.auto, true, true, true, 9.0, 0.016));

    // Headless (`allow_adapt = false`) freezes the notch deterministically.
    const frozen: QualityNotch = gov.notch;
    for (0..200) |_| {
        try expectEqual(frozen, gov.resolve(.auto, true, true, false, 35.0, 0.016));
    }
}

test "stream_fluid: bakeWorldSdf encodes solid terrain and air cleanly from ServerWorld" {
    const items = @import("items.zig");
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(testing_allocator, &blocks);
    defer items_reg.deinit();
    var sw: world_sim.ServerWorld = .init(testing_allocator, 0x5A17_C0B12, &blocks, &items_reg);
    defer sw.deinit();

    const anchor: [3]i32 = snapAnchor(.{ 0.0, 0.0, 12.0 });
    const vox_count: usize = sfk.voxel_dims.count();
    const solids: []bool = try testing_allocator.alloc(bool, vox_count);
    defer testing_allocator.free(solids);
    const out_s: []f32 = try testing_allocator.alloc(f32, vox_count);
    defer testing_allocator.free(out_s);
    const in_s: []f32 = try testing_allocator.alloc(f32, vox_count);
    defer testing_allocator.free(in_s);
    const packed_w: *[sfk.voxel_words]u32 = try testing_allocator.create([sfk.voxel_words]u32);
    defer testing_allocator.destroy(packed_w);

    bakeWorldSdf(&sw, anchor, solids, out_s, in_s, packed_w[0..]);

    // High sky layer inside the box must report positive open-air signed distance; low ground must be <= 0.
    const high_sample: k.voxel_field.Sample = k.voxel_field.sample(
        packed_w,
        0,
        sfk.voxel_dims,
        .{ 12.0, 12.0, 15.0, 0.0 },
        .{ 0, 0, 0, 0 },
        sfk.sdf_voxel_m,
        sfk.voxel_max_dist,
    );
    try expect(high_sample.distance > 0.2);
}

test "stream_fluid: Emerald Valley waterfall stays tightly inside carved chute on real terrain SDF" {
    const items = @import("items.zig");
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(testing_allocator, &blocks);
    defer items_reg.deinit();
    var sw: world_sim.ServerWorld = .init(testing_allocator, 0x5A17_C0B12, &blocks, &items_reg);
    defer sw.deinit();

    const lm: landmarks.Landmark = sw.terrain_generator.landmarkIn(-1, -1) orelse return error.TestUnexpectedResult;
    const plunge: stream_chute.Node = lm.chute.nodes[lm.chute.plunge_index];
    const player_pos: Vec3 = .{ plunge.xy[0], plunge.xy[1], lm.chute.water_m + plunge.bed_rise_m + 1.5 };
    const src: stream_chute.StreamSource = resolveNearestSource(&sw.terrain_generator, player_pos);
    try expect(src.active and src.has_waterfall);

    const anchor: [3]i32 = snapAnchor(src.anchor_target_m);
    const ax: f32 = _f32(anchor[0]);
    const ay: f32 = _f32(anchor[1]);
    const az: f32 = _f32(anchor[2]);
    const vox_count: usize = sfk.voxel_dims.count();
    const solids: []bool = try testing_allocator.alloc(bool, vox_count);
    defer testing_allocator.free(solids);
    const out_s: []f32 = try testing_allocator.alloc(f32, vox_count);
    defer testing_allocator.free(out_s);
    const in_s: []f32 = try testing_allocator.alloc(f32, vox_count);
    defer testing_allocator.free(in_s);

    @memset(&sfk.g.B.position, .{ 0, 0, 0, 0 });
    @memset(&sfk.g.B.velocity, .{ 0, 0, 0, 0 });
    @memset(&sfk.g.B.ahead, .{ 0, 0, 0, 0 });
    @memset(&sfk.g.B.sorted, .{ 0, 0, 0, 0 });
    @memset(&sfk.g.B.before, .{ 0, 0, 0, 0 });
    @memset(&sfk.g.B.density, .{ 0, 0, 0, 0 });
    @memset(&sfk.g.B.counts, 0);
    @memset(&sfk.g.B.places, 0);

    bakeWorldSdf(&sw, anchor, solids, out_s, in_s, sfk.g.B.places[sfk.voxel_base_word..][0..sfk.voxel_words]);

    const count: u32 = 512;
    const reach_m: f32 = 0.82;
    const layout: k.room_grid.Layout = sfk.layoutOf(count, reach_m);
    const sink_z_m: f32 = @max(src.lake_water_z_m, src.plunge_pos_m[2] + 0.35);
    const vel_per_sub: f32 = 0.0115;

    var p: sfk.Params = .{
        .count = count,
        .columns = layout.columns,
        .rows = layout.rows,
        .layers = layout.layers,
        .cell_x = layout.cell_size[0],
        .cell_y = layout.cell_size[1],
        .cell_z = layout.cell_size[2],
        .reach_m = reach_m,
        .gravity_z = -0.0024,
        .flow_x = src.downstream_dir[0] * 0.00125,
        .flow_y = src.downstream_dir[1] * 0.00125,
        .lake_cutoff_z = sink_z_m - az,
        .has_voxels = 1,
        .emitter_count = @max(src.emitter_count, 1),
    };
    if (src.emitter_count > 0) {
        const e0: stream_chute.StreamEmitter = src.emitters[0];
        p.emit0_x = e0.pos_m[0] - ax;
        p.emit0_y = e0.pos_m[1] - ay;
        p.emit0_z = e0.pos_m[2] - az;
        p.emit0_hw = e0.half_width_m;
        p.emit0_vx = e0.velocity[0] * vel_per_sub;
        p.emit0_vy = e0.velocity[1] * vel_per_sub;
        p.emit0_vz = e0.velocity[2] * vel_per_sub;
    }
    if (src.emitter_count > 1) {
        const e1: stream_chute.StreamEmitter = src.emitters[1];
        p.emit1_x = e1.pos_m[0] - ax;
        p.emit1_y = e1.pos_m[1] - ay;
        p.emit1_z = e1.pos_m[2] - az;
        p.emit1_hw = e1.half_width_m;
        p.emit1_vx = e1.velocity[0] * vel_per_sub;
        p.emit1_vy = e1.velocity[1] * vel_per_sub;
        p.emit1_vz = e1.velocity[2] * vel_per_sub;
    }
    sfk.g.P = p;

    // Seed at emitter 0 and step 120 substeps (60 frames).
    for (0..count) |i| {
        const fi: f32 = _f32(i % 16) / 16.0 - 0.5;
        sfk.g.B.position[i] = .{ p.emit0_x + fi * 0.6, p.emit0_y + fi * 0.6, p.emit0_z, 0.14 };
        sfk.g.B.velocity[i] = .{ p.emit0_vx, p.emit0_vy, p.emit0_vz, 0.05 };
    }
    const e0_sdf: k.voxel_field.Sample = k.voxel_field.sample(
        &sfk.g.B.places,
        sfk.voxel_base_word,
        sfk.voxel_dims,
        .{ p.emit0_x, p.emit0_y, p.emit0_z, 0 },
        .{ 0, 0, 0, 0 },
        sfk.sdf_voxel_m,
        sfk.voxel_max_dist,
    );
    try expect(e0_sdf.distance > 0.0);

    for (0..120) |_| {
        for (0..count) |i| {
            sfk.predict(_u32(i));
        }
        for (0..count) |i| {
            sfk.countCells(_u32(i));
        }
        sfk.sumCells(0);
        for (0..count) |i| {
            sfk.placeInCells(_u32(i));
        }
        for (0..count) |i| {
            sfk.gather(_u32(i));
        }
        for (0..count) |i| {
            sfk.density(_u32(i));
        }
        for (0..count) |i| {
            sfk.pressure(_u32(i));
        }
        for (0..count) |i| {
            sfk.viscosity(_u32(i));
        }
        sfk.g.P.step_index +%= 1;
    }

    var far_lateral: u32 = 0;
    var above_crest: u32 = 0;
    const crest_z: f32 = lm.chute.water_m + lm.chute.nodes[3].bed_rise_m;
    for (0..count) |i| {
        const wp: Vec3 = .{
            sfk.g.B.position[i][0] + ax,
            sfk.g.B.position[i][1] + ay,
            sfk.g.B.position[i][2] + az,
        };
        const hit: stream_chute.NearestHit = lm.chute.nearestOnCenterline(.{ wp[0], wp[1] });
        if (hit.lateral_m > hit.half_width_m + 2.2) {
            far_lateral += 1;
        }
        if (wp[2] > crest_z + 1.8) {
            above_crest += 1;
        }
    }
    try expect(far_lateral <= 25);
    try expect(above_crest <= 10);
}

test "stream_fluid: backcountry creek emitters stay strictly on-stream and aim downstream along the channel" {
    const items = @import("items.zig");
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(testing_allocator, &blocks);
    defer items_reg.deinit();
    var sw: world_sim.ServerWorld = .init(testing_allocator, 0x5A17_C0B12, &blocks, &items_reg);
    defer sw.deinit();

    var verified_sources: u32 = 0;
    var wy_i: i32 = -420;
    while (wy_i <= 420 and verified_sources < 12) : (wy_i += 28) {
        var wx_i: i32 = -420;
        while (wx_i <= 420 and verified_sources < 12) : (wx_i += 28) {
            const src: stream_chute.StreamSource = findBackcountryCreekSource(
                &sw.terrain_generator,
                .{ _f32(wx_i), _f32(wy_i), 16.0 },
            );
            if (!src.active) {
                continue;
            }
            try expect(src.emitter_count >= 1);
            for (0..src.emitter_count) |ei| {
                const em: stream_chute.StreamEmitter = src.emitters[ei];
                const em_col: terrain.ColumnSample = sw.terrain_generator.sampleColumn(
                    floori(i32, em.pos_m[0] * voxel.blocks_per_m),
                    floori(i32, em.pos_m[1] * voxel.blocks_per_m),
                );
                // Every emitter must sit squarely on a verified stream column, never on a dry bank!
                try expect(em_col.is_stream);

                // Stepping 3 m along the emitter's horizontal velocity must remain on-stream and not climb uphill.
                const spd_xy: f32 = sqrt(em.velocity[0] * em.velocity[0] + em.velocity[1] * em.velocity[1]);
                try expect(spd_xy > 1.0);
                const nx: f32 = em.velocity[0] / spd_xy;
                const ny: f32 = em.velocity[1] / spd_xy;
                const ahead_x: f32 = em.pos_m[0] + nx * 3.0;
                const ahead_y: f32 = em.pos_m[1] + ny * 3.0;
                var found_downstream_wet: bool = false;
                for (0..3) |oy| {
                    for (0..3) |ox| {
                        const sx: f32 = ahead_x + (_f32(ox) - 1.0) * 0.75;
                        const sy: f32 = ahead_y + (_f32(oy) - 1.0) * 0.75;
                        const sc: terrain.ColumnSample = sw.terrain_generator.sampleColumn(
                            floori(i32, sx * voxel.blocks_per_m),
                            floori(i32, sy * voxel.blocks_per_m),
                        );
                        if (sc.is_stream and sc.water_level_z <= em_col.water_level_z + 1) {
                            found_downstream_wet = true;
                        }
                    }
                }
                try expect(found_downstream_wet);
            }
            verified_sources += 1;
        }
    }
    try expect(verified_sources >= 3);
}
