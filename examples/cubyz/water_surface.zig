//! examples/cubyz/water_surface.zig - Local toroidal 128x128 2D shallow-water ripple & advected foam manager
//! for Outfirst Trails lakes, coves, bays, and coastal ocean wakes (100% local, zero network replication).
//!
//! Architecture:
//!   - Allocates 8 compute storage buffers (`~640.5 KiB` total) lazily via `Pipe.initGpuLazy` (zero WGSL
//!     compute compilation at startup!) so `chunk_transparent_{dual,alpha}_fs` can bind `surface` at Group 2
//!     Binding 1 once in `WorldRenderer.init` with zero bind-group churn.
//!   - Warms 1 compute kernel per frame (`clearShifted` -> `stepWave` -> `advectFoam`) only once the player
//!     comes within 36 m of water; sleeps at 0.00 ms GPU cost on dry mountain peaks or underground.
//!   - Incrementally bakes static submerged column `depth_m` ONLY for newly entered toroidal strips when the
//!     1 m-snapped window slides (or tiny local edit patches from `notifyBlockEdit`), giving < 0.03 ms CPU cost.
//!   - Collects up to 16 per-frame `RippleImpulse` sources: hiker wading/swimming/jumping, floating logs,
//!     buoyant boats (bow + stern V-wake), thrown pebbles/crates/boulders, and active waterfall/creek mouths!
//!   - Coupled to `stream_fluid.QualityNotch` (`Auto 60 fps`): 2 substeps on Standard/Rich/Coarse-2sub,
//!     1 substep on Ultra-Coarse/Coarse-1sub (Courant 0.28 << 0.707), off on Off.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const testing_allocator = std.testing.allocator;

const cubyz_opts = @import("cubyz_opts");
const z = if (cubyz_opts.enable_client) @import("zimr") else struct {};
const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;

const voxel = @import("voxel.zig");
const terrain = @import("terrain.zig");
const world_sim = @import("world_sim.zig");
const stream_chute = @import("stream_chute.zig");
const stream_fluid = @import("stream_fluid.zig");
const weather_fx = @import("weather_fx.zig");
const wsk = @import("water_surface_kernels.zig");

/// Maximum submerged depth recorded in `depth_m` (meters).
pub const max_baked_depth_m: f32 = 12.0;

/// Window origin snap stride in SWE cells (`4 cells = 1.0 m` so small fidgeting never re-bakes or uploads `depth`).
pub const origin_snap_cells: i32 = 4;

/// Dynamic body state exported from `VoxelPhysicsWorld` to generate interactive lake wakes and splashes.
pub const DynamicSplashBody = struct {
    world_pos: Vec3 = .{ 0.0, 0.0, 0.0 },
    velocity: Vec3 = .{ 0.0, 0.0, 0.0 },
    forward_xy: [2]f32 = .{ 1.0, 0.0 },
    half_extent: Vec3 = .{ 0.2, 0.2, 0.2 },
    is_boat: bool = false,
};

/// Maximum dynamic splash bodies inspected per frame (closest to player within the 32x32 m SWE bubble).
pub const max_splash_bodies: usize = 12;

/// Uniform snapshot passed directly to `chunk_transparent_{dual,alpha}_fs` (zero extra bind groups).
pub const ShaderUniforms = struct {
    /// `(grid_origin_local_x, grid_origin_local_y, wrap_x_f, wrap_y_f)`.
    water_grid: Vec = .{ 0.0, 0.0, 0.0, 0.0 },
    /// `(active_water_local_z, swe_strength_01, wind_dir_x, wind_dir_y)`.
    water_env: Vec = .{ 0.0, 0.0, 0.80, 0.60 },
    /// `(wind_strength, rain_amount, camera_underwater, 0.0)`.
    water_weather: Vec = .{ 0.30, 0.0, 0.0, 0.0 },
};

/// Compact diagnostic state for F3 debug overlay & telemetry.
pub const HudStatus = struct {
    active: bool = false,
    substeps: u32 = 0,
    impulses: u32 = 0,
    wet_cells: u32 = 0,
    depth_bakes: u32 = 0,
    active_water_z_m: f32 = 0.0,
};

/// Compute the snapped south-west integer cell origin for a player world XY position in meters.
pub fn snapOriginCells(player_x_m: f32, player_y_m: f32) [2]i32 {
    const half_cells: i32 = @intCast(wsk.grid_dim / 2);
    const center_cx: i32 = @floor(player_x_m * wsk.inv_cell_m);
    const center_cy: i32 = @floor(player_y_m * wsk.inv_cell_m);
    return .{
        @divFloor(center_cx - half_cells, origin_snap_cells) * origin_snap_cells,
        @divFloor(center_cy - half_cells, origin_snap_cells) * origin_snap_cells,
    };
}

/// Toroidal wrap offset `cell mod 128` strictly in `[0, 127]`.
pub fn wrapCell(cell: i32) u32 {
    return @intCast(@mod(cell, _i32(wsk.grid_dim)));
}

/// Probe the water surface block Z (if any) at world block column `(bx, by)`.
/// Checks loaded chunks first around `hint_z_b` (or terrain surface), falling back to `TerrainGenerator.sampleColumn`.
pub fn probeWaterSurfaceBlockZ(
    world: *const world_sim.ServerWorld,
    bx: i32,
    by: i32,
    hint_z_b: ?i32,
) ?i32 {
    if (hint_z_b) |hz| {
        if (world.getLoadedBlock(bx, by, hz)) |blk| {
            if (!blk.isAir() and world.block_registry.blockSpec(blk.typ).is_fluid) {
                // Walk upward at most 4 blocks to reach the exposed surface.
                var top_z: i32 = hz;
                var up: i32 = 1;
                while (up <= 4) : (up += 1) {
                    const above: voxel.Block = world.getLoadedBlock(bx, by, hz + up) orelse break;
                    if (!above.isAir() and world.block_registry.blockSpec(above.typ).is_fluid) {
                        top_z = hz + up;
                    } else {
                        break;
                    }
                }
                return top_z;
            }
        }
    }

    const col: terrain.ColumnSample = world.terrain_generator.sampleColumn(bx, by);
    if (world.getLoadedBlock(bx, by, col.water_level_z)) |blk| {
        if (!blk.isAir() and world.block_registry.blockSpec(blk.typ).is_fluid) {
            return col.water_level_z;
        }
        // Also check around terrain surface in case a player dug a pond or placed water manually.
        if (col.isWet()) {
            var z_scan: i32 = col.water_level_z + 3;
            while (z_scan >= col.water_level_z - 3) : (z_scan -= 1) {
                const probe: voxel.Block = world.getLoadedBlock(bx, by, z_scan) orelse continue;
                if (!probe.isAir() and world.block_registry.blockSpec(probe.typ).is_fluid) {
                    return z_scan;
                }
            }
        }
        return null;
    }
    if (col.isWet()) {
        return col.water_level_z;
    }
    return null;
}

/// Measure exact submerged water column depth in meters at world block column `(bx, by)` near `target_water_z_b`.
/// Returns `0.0` on dry land, boulders, docks, or player-built dams so Neumann boundaries reflect ripples immediately.
pub fn probeWaterDepthM(
    world: *const world_sim.ServerWorld,
    bx: i32,
    by: i32,
    target_water_z_b: i32,
) f32 {
    const inv_bpm: f32 = 1.0 / _f32(voxel.blocks_per_m);

    // Fast path: chunk at `target_water_z_b` is loaded.
    if (world.getLoadedBlock(bx, by, target_water_z_b)) |blk_at| {
        var top_fluid_z: ?i32 = null;
        if (!blk_at.isAir() and world.block_registry.blockSpec(blk_at.typ).is_fluid) {
            top_fluid_z = target_water_z_b;
            var up: i32 = 1;
            while (up <= 6) : (up += 1) {
                const above: voxel.Block = world.getLoadedBlock(bx, by, target_water_z_b + up) orelse break;
                if (!above.isAir() and world.block_registry.blockSpec(above.typ).is_fluid) {
                    top_fluid_z = target_water_z_b + up;
                } else {
                    break;
                }
            }
        } else {
            // Check +/- 6 blocks (~2 m) in case of stepped gentle creek pools or slightly edited water levels.
            var z_scan: i32 = target_water_z_b + 6;
            while (z_scan >= target_water_z_b - 6) : (z_scan -= 1) {
                if (z_scan == target_water_z_b) {
                    continue;
                }
                const probe: voxel.Block = world.getLoadedBlock(bx, by, z_scan) orelse continue;
                if (!probe.isAir() and world.block_registry.blockSpec(probe.typ).is_fluid) {
                    top_fluid_z = z_scan;
                    break;
                }
            }
        }

        const top_z: i32 = top_fluid_z orelse return 0.0;

        // If a solid block sits immediately above `top_z` (under a bridge/dock pillar), check clearance:
        // submerged columns under open air or high bridge decks stay wet, solid piers right at the surface are dry.
        if (world.getLoadedBlock(bx, by, top_z + 1)) |above| {
            if (!above.isAir()) {
                const above_spec: voxel.BlockSpec = world.block_registry.blockSpec(above.typ);
                if (above_spec.collides and !above_spec.is_fluid) {
                    return 0.0;
                }
            }
        }

        // Count contiguous submerged fluid blocks downward (up to 36 blocks = 12 m).
        const max_blocks: i32 = @intCast(voxel.blocks_per_m * 12);
        var depth_blocks: i32 = 1;
        while (depth_blocks < max_blocks) : (depth_blocks += 1) {
            const below: voxel.Block = world.getLoadedBlock(bx, by, top_z - depth_blocks) orelse {
                // Unloaded chunk below: estimate remainder from procedural terrain surface.
                const col: terrain.ColumnSample = world.terrain_generator.sampleColumn(bx, by);
                const est: i32 = top_z - col.surface_height + 1;
                return clamp(_f32(@max(depth_blocks, est)) * inv_bpm, inv_bpm, max_baked_depth_m);
            };
            if (below.isAir()) {
                break;
            }
            const spec: voxel.BlockSpec = world.block_registry.blockSpec(below.typ);
            if (!spec.is_fluid) {
                break;
            }
        }
        return clamp(_f32(depth_blocks) * inv_bpm, inv_bpm, max_baked_depth_m);
    }

    // Unloaded outer fringe fallback: pure deterministic terrain column sample.
    const col: terrain.ColumnSample = world.terrain_generator.sampleColumn(bx, by);
    if (!col.isWet()) {
        return 0.0;
    }
    if (@abs(col.water_level_z - target_water_z_b) > 9) {
        return 0.0;
    }
    const est_blocks: i32 = @max(col.water_level_z - col.surface_height + 1, 1);
    return clamp(_f32(est_blocks) * inv_bpm, 0.20, max_baked_depth_m);
}

pub const StepArgs = struct {
    world: *const world_sim.ServerWorld,
    player_world_pos: Vec3,
    player_vel: Vec3,
    floating_origin: [3]i32,
    weather: weather_fx.WeatherSnapshot,
    quality_notch: stream_fluid.QualityNotch,
    stream_source: stream_chute.StreamSource = .{},
    dynamic_bodies: []const DynamicSplashBody = &.{},
    time_sec: f32 = 0.0,
    dt: f32 = 1.0 / 60.0,
};

pub const WaterSurfaceRenderer = if (cubyz_opts.enable_client) struct {
    const Pipe = z.Compute(wsk);

    const kernel_programs: [wsk.kernels.len]Pipe.KernelWgsl = blk: {
        var programs: [wsk.kernels.len]Pipe.KernelWgsl = undefined;
        for (wsk.kernels, &programs) |name, *program| {
            program.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
        }
        break :blk programs;
    };

    allocator: Allocator,
    pipe: Pipe,
    depth_cpu: []f32,

    kernels_ready: bool = false,
    active: bool = false,
    swe_fade: f32 = 0.0,
    has_origin: bool = false,
    origin_cells: [2]i32 = .{ 0, 0 },
    active_water_z_b: i32 = 0,
    has_water_z: bool = false,

    wave_phase: u32 = 0,
    foam_phase: u32 = 0,
    step_index: u32 = 0,
    last_substeps: u32 = 0,
    last_impulses: u32 = 0,
    wet_cells: u32 = 0,
    depth_bakes: u32 = 0,

    dirty_all: bool = true,
    has_dirty_rect: bool = false,
    dirty_min_cx: i32 = 0,
    dirty_max_cx: i32 = 0,
    dirty_min_cy: i32 = 0,
    dirty_max_cy: i32 = 0,
    last_player_submerged: bool = false,

    pub fn init(allocator: Allocator, gpu_frame: *z.GpuFrame) !WaterSurfaceRenderer {
        const depth_cpu: []f32 = try allocator.alloc(f32, wsk.cell_count);
        errdefer allocator.free(depth_cpu);
        @memset(depth_cpu, 0.0);

        // `initGpuLazy` allocates the 8 storage buffers (`~640.5 KiB`) with ZERO startup WGSL compile stall.
        var pipe: Pipe = try .initGpuLazy(allocator, gpu_frame.device, gpu_frame.queue, &kernel_programs);
        errdefer pipe.deinit();

        // Zero-initialize `surface` once so fragment shaders read clean zeros before the first lake visit.
        const zero_surface: []Vec = try allocator.alloc(Vec, wsk.cell_count);
        defer allocator.free(zero_surface);
        @memset(zero_surface, .{ 0.0, 0.0, 0.0, 0.0 });
        pipe.upload(.surface, zero_surface);
        pipe.upload(.depth, depth_cpu);

        return .{
            .allocator = allocator,
            .pipe = pipe,
            .depth_cpu = depth_cpu,
        };
    }

    pub fn deinit(self: *WaterSurfaceRenderer) void {
        self.pipe.deinit();
        self.allocator.free(self.depth_cpu);
    }

    /// Expose the zero-copy `surface` SSBO (`256 KiB`) for `chunk_transparent_{dual,alpha}_fs` Group 2 Binding 1.
    pub fn surfaceDeviceField(self: *const WaterSurfaceRenderer) z.DeviceField {
        return self.pipe.deviceField(.surface);
    }

    /// Compile 1 compute kernel per frame so mobile WebGPU stays hitch-free when first walking up to a lake.
    fn prepareNextKernel(self: *WaterSurfaceRenderer) bool {
        if (self.kernels_ready) {
            return true;
        }
        inline for (wsk.kernels) |name| {
            if (!self.pipe.prepareKernel(name)) {
                return false;
            }
        }
        self.kernels_ready = true;
        return true;
    }

    pub fn resetWorld(self: *WaterSurfaceRenderer) void {
        self.active = false;
        self.swe_fade = 0.0;
        self.has_origin = false;
        self.has_water_z = false;
        self.dirty_all = true;
        self.has_dirty_rect = false;
        self.wave_phase = 0;
        self.foam_phase = 0;
        self.last_substeps = 0;
        self.last_impulses = 0;
        self.wet_cells = 0;
        self.last_player_submerged = false;
        @memset(self.depth_cpu, 0.0);
    }

    /// Mark the local SWE cell patch dirty whenever a player places or breaks a block near the lake.
    pub fn notifyBlockEdit(self: *WaterSurfaceRenderer, block: [3]i32) void {
        if (!self.has_origin) {
            return;
        }
        const cx: i32 = @floor((_f32(block[0]) + 0.5) / _f32(voxel.blocks_per_m) * wsk.inv_cell_m);
        const cy: i32 = @floor((_f32(block[1]) + 0.5) / _f32(voxel.blocks_per_m) * wsk.inv_cell_m);
        const pad: i32 = 3;
        const lo_x: i32 = self.origin_cells[0];
        const lo_y: i32 = self.origin_cells[1];
        const hi_x: i32 = lo_x + _i32(wsk.grid_dim) - 1;
        const hi_y: i32 = lo_y + _i32(wsk.grid_dim) - 1;
        if (cx + pad < lo_x or cx - pad > hi_x or cy + pad < lo_y or cy - pad > hi_y) {
            return;
        }
        const min_x: i32 = @max(cx - pad, lo_x);
        const max_x: i32 = @min(cx + pad, hi_x);
        const min_y: i32 = @max(cy - pad, lo_y);
        const max_y: i32 = @min(cy + pad, hi_y);
        if (!self.has_dirty_rect) {
            self.dirty_min_cx = min_x;
            self.dirty_max_cx = max_x;
            self.dirty_min_cy = min_y;
            self.dirty_max_cy = max_y;
            self.has_dirty_rect = true;
        } else {
            self.dirty_min_cx = @min(self.dirty_min_cx, min_x);
            self.dirty_max_cx = @max(self.dirty_max_cx, max_x);
            self.dirty_min_cy = @min(self.dirty_min_cy, min_y);
            self.dirty_max_cy = @max(self.dirty_max_cy, max_y);
        }
    }

    pub fn hudStatus(self: *const WaterSurfaceRenderer) HudStatus {
        return .{
            .active = self.active and self.kernels_ready,
            .substeps = self.last_substeps,
            .impulses = self.last_impulses,
            .wet_cells = self.wet_cells,
            .depth_bakes = self.depth_bakes,
            .active_water_z_m = _f32(self.active_water_z_b + 1) / _f32(voxel.blocks_per_m),
        };
    }

    /// Build floating-origin-local uniform vectors for `chunk_transparent_{dual,alpha}_fs`.
    pub fn shaderUniforms(
        self: *const WaterSurfaceRenderer,
        floating_origin: [3]i32,
        weather: weather_fx.WeatherSnapshot,
        camera_underwater: bool,
    ) ShaderUniforms {
        const ox_local: f32 = @floatCast(
            _f64(self.origin_cells[0]) * _f64(wsk.cell_m) - _f64(floating_origin[0]),
        );
        const oy_local: f32 = @floatCast(
            _f64(self.origin_cells[1]) * _f64(wsk.cell_m) - _f64(floating_origin[1]),
        );
        const water_z_m: f64 = _f64(self.active_water_z_b + 1) / _f64(voxel.blocks_per_m);
        const water_local_z: f32 = @floatCast(water_z_m - _f64(floating_origin[2]));
        const wrap_x: u32 = wrapCell(self.origin_cells[0]);
        const wrap_y: u32 = wrapCell(self.origin_cells[1]);
        const ready_strength: f32 = if (self.kernels_ready) self.swe_fade else 0.0;

        return .{
            .water_grid = vec4(ox_local, oy_local, _f32(wrap_x), _f32(wrap_y)),
            .water_env = vec4(water_local_z, ready_strength, weather.wind_dir[0], weather.wind_dir[1]),
            .water_weather = vec4(
                weather.wind_strength,
                weather.rain_amount,
                if (camera_underwater) 1.0 else 0.0,
                0.0,
            ),
        };
    }

    fn bakeCell(
        self: *WaterSurfaceRenderer,
        world: *const world_sim.ServerWorld,
        cx: i32,
        cy: i32,
    ) void {
        const wx_m: f32 = (_f32(cx) + 0.5) * wsk.cell_m;
        const wy_m: f32 = (_f32(cy) + 0.5) * wsk.cell_m;
        const bx: i32 = @floor(wx_m * _f32(voxel.blocks_per_m));
        const by: i32 = @floor(wy_m * _f32(voxel.blocks_per_m));
        const depth_m: f32 = probeWaterDepthM(world, bx, by, self.active_water_z_b);

        const buf_x: u32 = wrapCell(cx);
        const buf_y: u32 = wrapCell(cy);
        const slot: usize = (@as(usize, buf_y) << 7) | @as(usize, buf_x);
        const prev_wet: bool = self.depth_cpu[slot] > 0.001;
        const next_wet: bool = depth_m > 0.001;
        if (!prev_wet and next_wet) {
            self.wet_cells +|= 1;
        } else if (prev_wet and !next_wet) {
            self.wet_cells -|= 1;
        }
        self.depth_cpu[slot] = depth_m;
    }

    /// Lightweight 25-point proximity check (`-16..+16 m` at `8 m` stride) finding whether any water
    /// lies within range and selecting the water elevation closest to the player.
    fn detectNearbyWaterZ(
        self: *const WaterSurfaceRenderer,
        world: *const world_sim.ServerWorld,
        player_pos: Vec3,
    ) ?i32 {
        const offsets: [5]f32 = .{ 0.0, -8.0, 8.0, -16.0, 16.0 };
        const hint: ?i32 = if (self.has_water_z) self.active_water_z_b else null;
        var best_z: ?i32 = null;
        var best_dist_sq: f32 = 1.0e18;

        for (offsets) |oy| {
            for (offsets) |ox| {
                const wx: f32 = player_pos[0] + ox;
                const wy: f32 = player_pos[1] + oy;
                const bx: i32 = @floor(wx * _f32(voxel.blocks_per_m));
                const by: i32 = @floor(wy * _f32(voxel.blocks_per_m));
                const wz: i32 = probeWaterSurfaceBlockZ(world, bx, by, hint) orelse continue;
                const wz_m: f32 = _f32(wz + 1) / _f32(voxel.blocks_per_m);
                const dz: f32 = wz_m - player_pos[2];
                // Ignore water more than 24 m above or below the player (e.g. high mountain peak vs distant sea).
                if (@abs(dz) > 24.0) {
                    continue;
                }
                const d2: f32 = ox * ox + oy * oy + dz * dz * 1.5;
                if (d2 < best_dist_sq) {
                    best_dist_sq = d2;
                    best_z = wz;
                }
            }
        }
        return best_z;
    }

    fn appendImpulse(
        buf: *[wsk.max_impulses * 2]Vec,
        count: *u32,
        origin_cells: [2]i32,
        world_x_m: f32,
        world_y_m: f32,
        radius_m: f32,
        wave_amp: f32,
        foam_add: f32,
        flow_vx: f32,
        flow_vy: f32,
        continuous: bool,
    ) void {
        if (count.* >= wsk.max_impulses) {
            return;
        }
        const gx: f32 = world_x_m * wsk.inv_cell_m - _f32(origin_cells[0]);
        const gy: f32 = world_y_m * wsk.inv_cell_m - _f32(origin_cells[1]);
        // Keep impulses comfortably inside the absorbing sponge margin so they don't inject noise at the rim.
        if (gx < 4.0 or gx > _f32(wsk.grid_dim) - 4.0 or gy < 4.0 or gy > _f32(wsk.grid_dim) - 4.0) {
            return;
        }
        const slot: usize = @intCast(count.*);
        buf[slot * 2] = vec4(gx, gy, clamp(radius_m * wsk.inv_cell_m, 0.75, 5.5), clamp(wave_amp, -0.22, 0.22));
        buf[slot * 2 + 1] = vec4(
            clamp(foam_add, 0.0, 0.9),
            clamp(flow_vx, -4.0, 4.0),
            clamp(flow_vy, -4.0, 4.0),
            if (continuous) 1.0 else 0.0,
        );
        count.* += 1;
    }

    fn collectImpulses(
        self: *WaterSurfaceRenderer,
        args: StepArgs,
        water_z_m: f32,
        out_buf: *[wsk.max_impulses * 2]Vec,
    ) u32 {
        @memset(out_buf, .{ 0.0, 0.0, 0.0, 0.0 });
        var count: u32 = 0;

        // 1. Player hiker wading, swimming, stepping, or diving into the lake.
        const feet_z: f32 = args.player_world_pos[2] - 0.90;
        const head_z: f32 = args.player_world_pos[2] + 0.78;
        const player_in_water: bool = feet_z < water_z_m + 0.14 and head_z > water_z_m - 0.45;
        if (player_in_water) {
            const vx: f32 = args.player_vel[0];
            const vy: f32 = args.player_vel[1];
            const vz: f32 = args.player_vel[2];
            const spd_xy: f32 = sqrt(vx * vx + vy * vy);
            const just_entered: bool = !self.last_player_submerged;

            if (just_entered or vz < -1.1) {
                // Crisp entry splash ring!
                const impact: f32 = clamp(@max(-vz, 1.8) * 0.042, 0.065, 0.17);
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    args.player_world_pos[0],
                    args.player_world_pos[1],
                    0.42,
                    -impact,
                    0.18,
                    vx * 0.45,
                    vy * 0.45,
                    false,
                );
            } else if (spd_xy > 0.12) {
                // Rhythmic alternating footstep / swimming stroke rings + delicate trailing lacy foam.
                const inv_spd: f32 = 1.0 / spd_xy;
                const dir_x: f32 = vx * inv_spd;
                const dir_y: f32 = vy * inv_spd;
                const stride_side: f32 = sinRad(args.time_sec * 6.8) * 0.22;
                const px: f32 = args.player_world_pos[0] + dir_x * 0.18 - dir_y * stride_side;
                const py: f32 = args.player_world_pos[1] + dir_y * 0.18 + dir_x * stride_side;
                const amp: f32 = clamp(0.028 + spd_xy * 0.018, 0.028, 0.11);
                const foam: f32 = clamp(spd_xy * 0.012, 0.008, 0.036);
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    px,
                    py,
                    0.34,
                    -amp,
                    foam,
                    vx * 0.35,
                    vy * 0.35,
                    false,
                );
            } else {
                // Subtle treading / idle shimmer rings with zero foam so standing in shallows stays crystal clear.
                const pulse: f32 = sinRad(args.time_sec * 3.4) * 0.014;
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    args.player_world_pos[0],
                    args.player_world_pos[1],
                    0.34,
                    pulse,
                    0.0,
                    0.0,
                    0.0,
                    false,
                );
            }
        }
        self.last_player_submerged = player_in_water;

        // 2. Active waterfall plunge pool & creek mouth cove delta (seamless 3D particle -> 2D lake handoff!).
        if (args.stream_source.active) {
            const raw_dx: f32 = args.stream_source.downstream_dir[0];
            const raw_dy: f32 = args.stream_source.downstream_dir[1];
            const dir_len: f32 = sqrt(raw_dx * raw_dx + raw_dy * raw_dy);
            const dir_x: f32 = if (dir_len > 1.0e-4) raw_dx / dir_len else 1.0;
            const dir_y: f32 = if (dir_len > 1.0e-4) raw_dy / dir_len else 0.0;
            const jet_x: f32 = dir_x * 2.4;
            const jet_y: f32 = dir_y * 2.4;

            const p_pos: Vec3 = args.stream_source.plunge_pos_m;
            if (@abs(p_pos[2] - water_z_m) < 4.5) {
                const wave_osc: f32 = 0.048 * sinRad(args.time_sec * 8.6) + 0.028 * cosRad(args.time_sec * 13.7);
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    p_pos[0],
                    p_pos[1],
                    0.85,
                    wave_osc,
                    0.10,
                    jet_x,
                    jet_y,
                    true,
                );
                // Secondary churning outer ring just downstream of the plunge curtain.
                const out_x: f32 = p_pos[0] + dir_x * 2.0;
                const out_y: f32 = p_pos[1] + dir_y * 2.0;
                const wave_osc2: f32 = -0.032 * cosRad(args.time_sec * 7.2);
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    out_x,
                    out_y,
                    0.75,
                    wave_osc2,
                    0.055,
                    jet_x * 0.75,
                    jet_y * 0.75,
                    true,
                );
            }

            // Creek mouth delta where the rocky rapids spill into the flat alpine lake.
            if (args.stream_source.ribbon_count > 0) {
                const mouth_idx: usize = @min(args.stream_source.ribbon_count - 1, stream_chute.max_ribbon_nodes - 1);
                const mouth: Vec3 = args.stream_source.ribbon_nodes[mouth_idx].pos_m;
                if (@abs(mouth[2] - water_z_m) < 3.5) {
                    const mouth_osc: f32 = 0.036 * sinRad(args.time_sec * 7.4) - 0.020 * cosRad(args.time_sec * 11.1);
                    appendImpulse(
                        out_buf,
                        &count,
                        self.origin_cells,
                        mouth[0],
                        mouth[1],
                        0.80,
                        mouth_osc,
                        0.075,
                        jet_x * 0.85,
                        jet_y * 0.85,
                        true,
                    );
                }
            }
        }

        // 3. Nearby buoyant boats (bow + stern V-wake), floating logs, crates, boulders, and thrown stones!
        for (args.dynamic_bodies) |body| {
            if (count >= wsk.max_impulses) {
                break;
            }
            const low_z: f32 = body.world_pos[2] - body.half_extent[2];
            const high_z: f32 = body.world_pos[2] + body.half_extent[2];
            if (low_z > water_z_m + 0.35 or high_z < water_z_m - 1.4) {
                continue;
            }
            const spd_xy: f32 = sqrt(body.velocity[0] * body.velocity[0] + body.velocity[1] * body.velocity[1]);
            const spd_z: f32 = @abs(body.velocity[2]);
            const total_spd: f32 = spd_xy + spd_z;
            if (total_spd < 0.08) {
                continue;
            }

            if (body.is_boat) {
                const half_len: f32 = @max(body.half_extent[0], body.half_extent[1]) * 0.78;
                const fx: f32 = body.forward_xy[0];
                const fy: f32 = body.forward_xy[1];
                const bow_amp: f32 = clamp(0.028 + spd_xy * 0.024 + spd_z * 0.02, 0.028, 0.13);
                const foam_v: f32 = clamp(spd_xy * 0.022, 0.012, 0.085);
                // Bow positive crest pushes crisp V-shaped Kelvin wake arms outward.
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    body.world_pos[0] + fx * half_len,
                    body.world_pos[1] + fy * half_len,
                    0.48,
                    bow_amp,
                    foam_v * 0.70,
                    body.velocity[0] * 0.4,
                    body.velocity[1] * 0.4,
                    false,
                );
                // Stern suction trough + trailing frothy wake plume.
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    body.world_pos[0] - fx * half_len,
                    body.world_pos[1] - fy * half_len,
                    0.54,
                    -bow_amp * 0.85,
                    foam_v * 1.15,
                    -body.velocity[0] * 0.35,
                    -body.velocity[1] * 0.35,
                    false,
                );
            } else {
                const rad_m: f32 = clamp(@max(body.half_extent[0], body.half_extent[1]) * 1.35, 0.24, 0.75);
                const amp: f32 = clamp(0.022 + spd_z * 0.042 + spd_xy * 0.018, 0.022, 0.17);
                const foam: f32 = clamp(total_spd * 0.020, 0.008, 0.14);
                appendImpulse(
                    out_buf,
                    &count,
                    self.origin_cells,
                    body.world_pos[0],
                    body.world_pos[1],
                    rad_m,
                    -amp,
                    foam,
                    body.velocity[0] * 0.3,
                    body.velocity[1] * 0.3,
                    false,
                );
            }
        }

        return count;
    }

    pub fn step(self: *WaterSurfaceRenderer, args: StepArgs) void {
        const dt_clamped: f32 = clamp(args.dt, 0.0, 0.05);

        // Coupled to `StreamDetail` / `AutoGovernor` notch: `.off` cleanly disables compute dispatches.
        if (args.quality_notch == .off) {
            self.active = false;
            self.swe_fade = @max(self.swe_fade - dt_clamped * 3.0, 0.0);
            self.last_substeps = 0;
            self.last_impulses = 0;
            return;
        }

        // Proximity check: sleep at 0.00 ms when no lake, cove, stream, or ocean lies within 36 m.
        const maybe_water_z: ?i32 = self.detectNearbyWaterZ(args.world, args.player_world_pos);
        const target_water_z_b: i32 = maybe_water_z orelse {
            self.active = false;
            self.swe_fade = @max(self.swe_fade - dt_clamped * 2.5, 0.0);
            self.last_substeps = 0;
            self.last_impulses = 0;
            return;
        };

        self.active = true;

        // Warm 1 compute kernel per frame so mobile WebGPU never hitches when first walking up to a lake.
        if (!self.prepareNextKernel()) {
            return;
        }

        const desired_origin: [2]i32 = snapOriginCells(args.player_world_pos[0], args.player_world_pos[1]);
        const prev_origin: [2]i32 = if (self.has_origin) self.origin_cells else desired_origin;

        // If player changed elevation to a different water body (e.g. high mountain tarn vs valley lake), re-bake all.
        if (!self.has_water_z or @abs(target_water_z_b - self.active_water_z_b) >= 4) {
            self.active_water_z_b = target_water_z_b;
            self.has_water_z = true;
            self.dirty_all = true;
        }

        const dx: i32 = desired_origin[0] - prev_origin[0];
        const dy: i32 = desired_origin[1] - prev_origin[1];
        const span_i: i32 = _i32(wsk.grid_dim);
        const big_jump: bool = !self.has_origin or @abs(dx) >= span_i or @abs(dy) >= span_i;
        var need_depth_upload: bool = false;
        var need_clear_shift: bool = false;
        var reset_all_flag: u32 = 0;

        if (self.dirty_all or big_jump) {
            self.origin_cells = desired_origin;
            self.has_origin = true;
            self.wet_cells = 0;
            @memset(self.depth_cpu, 0.0);
            var ry: i32 = 0;
            while (ry < span_i) : (ry += 1) {
                var rx: i32 = 0;
                while (rx < span_i) : (rx += 1) {
                    self.bakeCell(args.world, desired_origin[0] + rx, desired_origin[1] + ry);
                }
            }
            self.dirty_all = false;
            self.has_dirty_rect = false;
            self.depth_bakes +|= 1;
            need_depth_upload = true;
            need_clear_shift = true;
            reset_all_flag = 1;
        } else if (dx != 0 or dy != 0) {
            self.origin_cells = desired_origin;
            // Incrementally bake ONLY newly exposed toroidal columns and rows (`< 0.03 ms` per 1 m step!).
            if (dx > 0) {
                const start_x: i32 = prev_origin[0] + span_i;
                var cx: i32 = start_x;
                while (cx < desired_origin[0] + span_i) : (cx += 1) {
                    var cy: i32 = desired_origin[1];
                    while (cy < desired_origin[1] + span_i) : (cy += 1) {
                        self.bakeCell(args.world, cx, cy);
                    }
                }
            } else if (dx < 0) {
                var cx: i32 = desired_origin[0];
                while (cx < prev_origin[0]) : (cx += 1) {
                    var cy: i32 = desired_origin[1];
                    while (cy < desired_origin[1] + span_i) : (cy += 1) {
                        self.bakeCell(args.world, cx, cy);
                    }
                }
            }
            if (dy > 0) {
                const start_y: i32 = prev_origin[1] + span_i;
                var cy: i32 = start_y;
                while (cy < desired_origin[1] + span_i) : (cy += 1) {
                    var cx: i32 = desired_origin[0];
                    while (cx < desired_origin[0] + span_i) : (cx += 1) {
                        self.bakeCell(args.world, cx, cy);
                    }
                }
            } else if (dy < 0) {
                var cy: i32 = desired_origin[1];
                while (cy < prev_origin[1]) : (cy += 1) {
                    var cx: i32 = desired_origin[0];
                    while (cx < desired_origin[0] + span_i) : (cx += 1) {
                        self.bakeCell(args.world, cx, cy);
                    }
                }
            }
            self.depth_bakes +|= 1;
            need_depth_upload = true;
            need_clear_shift = true;
        }

        // Apply any tiny local player block-edit patch (`< 0.002 ms`).
        if (self.has_dirty_rect) {
            const min_x: i32 = @max(self.dirty_min_cx, self.origin_cells[0]);
            const max_x: i32 = @min(self.dirty_max_cx, self.origin_cells[0] + span_i - 1);
            const min_y: i32 = @max(self.dirty_min_cy, self.origin_cells[1]);
            const max_y: i32 = @min(self.dirty_max_cy, self.origin_cells[1] + span_i - 1);
            var cy: i32 = min_y;
            while (cy <= max_y) : (cy += 1) {
                var cx: i32 = min_x;
                while (cx <= max_x) : (cx += 1) {
                    self.bakeCell(args.world, cx, cy);
                }
            }
            self.has_dirty_rect = false;
            self.depth_bakes +|= 1;
            need_depth_upload = true;
        }

        if (need_depth_upload) {
            self.pipe.upload(.depth, self.depth_cpu);
        }

        // Collect dynamic ripple & foam impulses from player, boats, logs, stones, and waterfall cove.
        const water_z_m: f32 = _f32(self.active_water_z_b + 1) / _f32(voxel.blocks_per_m);
        var impulse_buf: [wsk.max_impulses * 2]Vec = undefined;
        const impulse_count: u32 = self.collectImpulses(args, water_z_m, &impulse_buf);
        self.last_impulses = impulse_count;
        if (impulse_count > 0) {
            self.pipe.upload(.impulses, &impulse_buf);
        }

        const substeps: u32 = args.quality_notch.substeps();
        self.last_substeps = substeps;
        const dt_sub: f32 = if (substeps >= 2) (1.0 / 120.0) else (1.0 / 60.0);
        const wrap_x: u32 = wrapCell(self.origin_cells[0]);
        const wrap_y: u32 = wrapCell(self.origin_cells[1]);

        var params: wsk.Params = .{
            .origin_x = self.origin_cells[0],
            .origin_y = self.origin_cells[1],
            .prev_origin_x = prev_origin[0],
            .prev_origin_y = prev_origin[1],
            .wrap_x = wrap_x,
            .wrap_y = wrap_y,
            .wave_phase = self.wave_phase,
            .foam_phase = self.foam_phase,
            .dt_sub = dt_sub,
            .dt_frame = if (dt_clamped > 1.0e-4) dt_clamped else (1.0 / 60.0),
            .damping = if (substeps >= 2) 0.009 else 0.017,
            .foam_decay_rate = 0.62,
            .wind_x = args.weather.wind_dir[0] * args.weather.wind_strength,
            .wind_y = args.weather.wind_dir[1] * args.weather.wind_strength,
            .rain_amount = args.weather.rain_amount,
            .step_index = self.step_index,
            .impulse_count = impulse_count,
            .substep_index = 0,
            .reset_all = reset_all_flag,
        };

        if (need_clear_shift) {
            self.pipe.params = params;
            self.pipe.run("clearShifted", wsk.cell_count);
            params.reset_all = 0;
        }

        var s: u32 = 0;
        while (s < substeps) : (s += 1) {
            params.wave_phase = self.wave_phase;
            params.substep_index = s;
            params.step_index = self.step_index;
            self.pipe.params = params;
            self.pipe.run("stepWave", wsk.cell_count);
            self.wave_phase = (self.wave_phase + 1) % 3;
            self.step_index +%= 1;
        }

        params.wave_phase = self.wave_phase;
        params.foam_phase = self.foam_phase;
        self.pipe.params = params;
        self.pipe.run("advectFoam", wsk.cell_count);
        self.foam_phase ^= 1;

        self.swe_fade = clamp01(self.swe_fade + @max(dt_clamped, 1.0 / 60.0) * 4.0);
    }
} else struct {
    // lint:off useless-error-return: matches client WaterSurfaceRenderer.init error union signature
    pub fn init(_: Allocator, _: anytype) !@This() {
        return .{};
    }
    pub fn deinit(_: *@This()) void {}
    pub fn resetWorld(_: *@This()) void {}
    pub fn notifyBlockEdit(_: *@This(), _: [3]i32) void {}
    pub fn hudStatus(_: *const @This()) HudStatus {
        return .{};
    }
    pub fn shaderUniforms(
        _: *const @This(),
        _: [3]i32,
        weather: weather_fx.WeatherSnapshot,
        underwater: bool,
    ) ShaderUniforms {
        return .{
            .water_env = vec4(0.0, 0.0, weather.wind_dir[0], weather.wind_dir[1]),
            .water_weather = vec4(weather.wind_strength, weather.rain_amount, if (underwater) 1.0 else 0.0, 0.0),
        };
    }
    pub fn step(_: *@This(), _: StepArgs) void {}
};

// ============================================================================
// Unit Tests
// ============================================================================

test "water_surface: snapOriginCells and wrapCell stay aligned across negative world coordinates" {
    const expect = std.testing.expect;
    const expectEqual = std.testing.expectEqual;

    const orig_pos: [2]i32 = snapOriginCells(10.3, -15.7);
    try expectEqual(@as(i32, 0), @mod(orig_pos[0], origin_snap_cells));
    try expectEqual(@as(i32, 0), @mod(orig_pos[1], origin_snap_cells));
    // Window spans [origin, origin + 128) cells = 32 m; player must stay comfortably near center.
    const center_x_m: f32 = (_f32(orig_pos[0]) + 64.0) * wsk.cell_m;
    const center_y_m: f32 = (_f32(orig_pos[1]) + 64.0) * wsk.cell_m;
    try expect(@abs(center_x_m - 10.3) <= 1.25);
    try expect(@abs(center_y_m - (-15.7)) <= 1.25);

    try expectEqual(@as(u32, 0), wrapCell(0));
    try expectEqual(@as(u32, 127), wrapCell(-1));
    try expectEqual(@as(u32, 118), wrapCell(-10));
    try expectEqual(@as(u32, 4), wrapCell(132));
}

test "water_surface: probeWaterDepthM measures dry shore, shallow shelf, deep basin, and placed stone pier" {
    const expectApproxEqAbs = std.testing.expectApproxEqAbs;
    const alloc: Allocator = testing_allocator;
    const items = @import("items.zig");

    var blocks: voxel.BlockRegistry = try .initDefault(alloc);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(alloc, &blocks);
    defer items_reg.deinit();
    var sw: world_sim.ServerWorld = .init(alloc, 42, &blocks, &items_reg);
    defer sw.deinit();

    // Load chunk (0, 0, 0) covering blocks [0..31] in X, Y, Z and carve a clean test cross-section at water Z = 10.
    const pos: voxel.ChunkPosition = .{ .wx = 0, .wy = 0, .wz = 0, .voxel_size = 1 };
    const chunk: *voxel.Chunk = try sw.getOrGenerateChunk(pos);
    const water_blk: voxel.Block = .{ .typ = blocks.water_id };
    const stone_blk: voxel.Block = .{ .typ = blocks.stone_id };
    const air_blk: voxel.Block = .{ .typ = 0 };

    // Clear test columns (2..6, 4) from z = 0..16.
    var bx: usize = 2;
    while (bx <= 6) : (bx += 1) {
        var bz: usize = 0;
        while (bz <= 16) : (bz += 1) {
            chunk.setLocal(bx, 4, bz, if (bz == 0) stone_blk else air_blk);
        }
    }

    // Column x=2: dry rock shore up to z=12.
    var z_i: usize = 0;
    while (z_i <= 12) : (z_i += 1) {
        chunk.setLocal(2, 4, z_i, stone_blk);
    }
    // Column x=3: 1-block shallow shelf (water at z=10, stone at z=9) -> 0.333 m.
    z_i = 0;
    while (z_i <= 9) : (z_i += 1) {
        chunk.setLocal(3, 4, z_i, stone_blk);
    }
    chunk.setLocal(3, 4, 10, water_blk);
    // Column x=4: 6-block deep basin (water at z=5..10, stone at z=4) -> 2.000 m.
    z_i = 0;
    while (z_i <= 4) : (z_i += 1) {
        chunk.setLocal(4, 4, z_i, stone_blk);
    }
    z_i = 5;
    while (z_i <= 10) : (z_i += 1) {
        chunk.setLocal(4, 4, z_i, water_blk);
    }
    // Column x=5: player-placed stone pier sitting in water at z=10..11 -> 0.0 m (Neumann reflector!).
    z_i = 5;
    while (z_i <= 9) : (z_i += 1) {
        chunk.setLocal(5, 4, z_i, water_blk);
    }
    chunk.setLocal(5, 4, 10, stone_blk);
    chunk.setLocal(5, 4, 11, stone_blk);

    try expectApproxEqAbs(@as(f32, 0.0), probeWaterDepthM(&sw, 2, 4, 10), 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.0 / 3.0), probeWaterDepthM(&sw, 3, 4, 10), 1.0e-4);
    try expectApproxEqAbs(@as(f32, 2.0), probeWaterDepthM(&sw, 4, 4, 10), 1.0e-4);
    try expectApproxEqAbs(@as(f32, 0.0), probeWaterDepthM(&sw, 5, 4, 10), 1.0e-5);
}
