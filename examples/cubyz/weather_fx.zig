//! examples/cubyz/weather_fx.zig - Wave 2 dynamic alpine weather, wind field & 1-draw GPU particles.
//!
//! Drives the shared client-side alpine wind vector (`wind_dir`, `wind_strength`, monotonic `wind_phase`,
//! gust waves) and smooth weather regimes (`clear`, `mist`, `rain`, `snow`, `auto` via `/weather`):
//!   - Couples wind into GPU foliage sway (`shaders/wind_sway.zig`), 3D cumulus cloud cover, valley mist,
//!     and `sky_light`-gated wet sheen / snow frost dusting in `shaders/land_shader.zig`.
//!   - Scans a lightweight 32x32 meter overhead shelter & canopy heightfield around the camera (caching
//!     chunk pointers and fast-skipping uniform air chunks) so rain & snow stop cleanly at cabin roofs,
//!     rock overhangs, water, and dense tree crowns while drifting alpine leaves detach strictly from
//!     real overhead canopies.
//!   - Draws all rain streaks, 6-fold snowflakes, tumbling autumn/pine leaves, and forest sunbeam motes
//!     in ONE vertex-pulled GPU-instanced draw call with zero VBOs and zero per-particle CPU loops.
//!
//! Pure CPU state, shelter scanning, and unit tests compile even when `cubyz_opts.enable_client == false`.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const sliceAsBytes = std.mem.sliceAsBytes;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const testing_allocator = std.testing.allocator;

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const floori = zm.floori;
const lerp = zm.lerp;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;
const clamp = zm.clamp;
const _i32 = zm._i32;

const cubyz_opts = @import("cubyz_opts");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");
const wind_sway = @import("shaders/wind_sway.zig");

const has_client: bool = cubyz_opts.enable_client;
const z = if (has_client) @import("zimr") else void;
const weather_vs_io = if (has_client) @import("cubyz_weather_particle_vs_io") else void;
const weather_vs_wgsl = if (has_client) @embedFile("weather_particle_vs.wgsl") else "";
const weather_fs_wgsl = if (has_client) @embedFile("weather_particle_fs.wgsl") else "";

/// Width and depth of the overhead shelter/canopy heightfield grid in 1.0 m cells.
pub const shelter_dim: usize = 32;
pub const shelter_cell_count: usize = shelter_dim * shelter_dim;
/// Two `f32` heights per cell: `[0] = solid_roof_local_z`, `[1] = canopy_local_z`.
pub const shelter_float_count: usize = shelter_cell_count * 2;
/// Sentinel stored when a column has no roof or canopy in the scanned vertical band.
pub const no_shelter_z_m: f32 = -9999.0;

/// Toroidal wrap dimensions (meters) matching `shaders/weather_particle_vs.zig`.
pub const vol_xy_m: i32 = 18;
pub const vol_z_m: i32 = 14;

/// Adaptive-60fps GPU instance budgets (desktop vs. mobile/low-resolution scaling).
pub const max_particles_desktop: u32 = 2400;
pub const max_particles_mobile: u32 = 1200;

/// Per-frame evaluated weather, wind, and surface-coupling parameters shared across all render passes.
pub const WeatherSnapshot = struct {
    /// Unit horizontal wind direction vector `(wx, wy)`.
    wind_dir: [2]f32 = .{ 0.80, 0.60 },
    /// Live gusted wind speed scalar (`0.22` gentle alpine breeze .. `1.35` storm gust).
    wind_strength: f32 = 0.30,
    /// Monotonically advancing wave phase (radians) driving `wind_sway.zig` with zero reversal pops.
    wind_phase: f32 = 0.0,
    /// Peak foliage vertex displacement amplitude in meters (`0.028 .. 0.084`).
    foliage_sway_amp_m: f32 = 0.032,
    /// Live rain intensity in `[0, 1]`.
    rain_amount: f32 = 0.0,
    /// Live snowfall intensity in `[0, 1]`.
    snow_amount: f32 = 0.0,
    /// Drifting canopy leaf and forest sunbeam mote activity in `[0, 1]`.
    leaf_amount: f32 = 0.82,
    /// Storm cloud overcast blend in `[0, 1]` darkening sky/sun and thickening 3D cumulus decks.
    overcast_amount: f32 = 0.0,
    /// Multiplier applied to `evaluateAtmosphere`'s dynamic lake-anchored valley mist density.
    mist_multiplier: f32 = 1.0,
    /// Live 3D cumulus cloud coverage fed directly to `sky_dome_fs.zig` (`0.54` clear .. `0.86` storm).
    cloud_coverage: f32 = 0.54,
    /// Outdoor surface rain wetness in `[0, 1]` (darkens porous surfaces + adds glossy wet sheen).
    wetness: f32 = 0.0,
    /// Outdoor upward-face snow/frost dusting in `[0, 1]` during alpine snowfall.
    snow_frost: f32 = 0.0,
    /// Multiplier on hybrid 3D + radial god rays (`> 1` in golden mist, dimmed during dense downpours).
    god_ray_scale: f32 = 1.0,
    /// Instantaneous storm cloud sheet lightning & landscape flash intensity in `[0, 1]`.
    lightning_flash: f32 = 0.0,
    /// Unit horizontal direction `(lx, ly)` toward the flashing storm cell inside the 3D cumulus deck.
    lightning_dir: [2]f32 = .{ -0.35, 0.94 },
};

/// Smooth client-side weather simulator supporting natural alpine breeze plus `/weather` overrides.
pub const WeatherState = struct {
    rain_amount: f32 = 0.0,
    snow_amount: f32 = 0.0,
    overcast_amount: f32 = 0.0,
    mist_boost: f32 = 0.0,
    wetness: f32 = 0.0,
    snow_frost: f32 = 0.0,
    wind_base: f32 = 0.30,
    leaf_amount: f32 = 0.82,
    wind_phase: f32 = 0.0,
    lightning_phase_s: f32 = 0.0,
    lightning_period_s: f32 = 5.2,
    lightning_dir: [2]f32 = .{ -0.35, 0.94 },
    lightning_seq: u32 = 0,
    last_preset: world_sim.ServerWorld.WeatherPreset = .auto,
    last_cmd_seq: u32 = 0,
    initialized: bool = false,

    const Targets = struct {
        rain: f32,
        snow: f32,
        overcast: f32,
        mist_boost: f32,
        wind_base: f32,
        leaf: f32,
        wetness: f32,
        snow_frost: f32,
    };

    fn targetsFor(preset: world_sim.ServerWorld.WeatherPreset, eye_altitude_m: f32) Targets {
        return switch (preset) {
            .clear => .{
                .rain = 0.0,
                .snow = 0.0,
                .overcast = 0.0,
                .mist_boost = 0.0,
                .wind_base = 0.32,
                .leaf = 0.88,
                .wetness = 0.0,
                .snow_frost = 0.0,
            },
            .mist => .{
                .rain = 0.0,
                .snow = 0.0,
                .overcast = 0.20,
                .mist_boost = 1.0,
                .wind_base = 0.40,
                .leaf = 0.72,
                .wetness = 0.14,
                .snow_frost = 0.0,
            },
            .rain => .{
                .rain = 1.0,
                .snow = 0.0,
                .overcast = 0.88,
                .mist_boost = 0.56,
                .wind_base = 0.96,
                .leaf = 0.22,
                .wetness = 1.0,
                .snow_frost = 0.0,
            },
            .storm => .{
                .rain = 1.0,
                .snow = 0.0,
                .overcast = 0.96,
                .mist_boost = 0.70,
                .wind_base = 1.28,
                .leaf = 0.28,
                .wetness = 1.0,
                .snow_frost = 0.0,
            },
            .snow => .{
                .rain = 0.0,
                .snow = 1.0,
                .overcast = 0.76,
                .mist_boost = 0.60,
                .wind_base = 0.62,
                .leaf = 0.0,
                .wetness = 0.0,
                .snow_frost = 1.0,
            },
            .auto => blk: {
                // Picturesque clear alpine breeze at valley/lake altitude; high alpine ridges above
                // 115 m gently pick up drifting summit snow flurries.
                const summit_snow: f32 = clamp01((eye_altitude_m - 115.0) / 35.0) * 0.60;
                break :blk .{
                    .rain = 0.0,
                    .snow = summit_snow,
                    .overcast = summit_snow * 0.45,
                    .mist_boost = 0.0,
                    .wind_base = 0.30 + summit_snow * 0.35,
                    .leaf = 0.82 * (1.0 - summit_snow),
                    .wetness = 0.0,
                    .snow_frost = summit_snow * 0.75,
                };
            },
        };
    }

    /// Crisp double-strike lightning envelope (`t` in seconds since strike start, active for `0.68 s`).
    fn lightningEnvelope(age_s: f32) f32 {
        if (age_s < 0.0 or age_s > 0.68) {
            return 0.0;
        }
        // Main electric bolt peak at ~0.07 s + quick restrike flicker at ~0.28 s + exponential glow tail.
        const d1: f32 = (age_s - 0.07) / 0.065;
        const d2: f32 = (age_s - 0.28) / 0.085;
        const p1: f32 = exp(-d1 * d1);
        const p2: f32 = 0.88 * exp(-d2 * d2);
        const tail: f32 = 0.35 * exp(-age_s * 5.2);
        return clamp01(@max(p1, p2) + tail * 0.45);
    }

    /// Advance weather transitions and continuous wind phase by `dt` seconds.
    pub fn step(
        self: *WeatherState,
        preset: world_sim.ServerWorld.WeatherPreset,
        cmd_seq: u32,
        time_sec: f32,
        dt: f32,
        eye_altitude_m: f32,
        look_xy: [2]f32,
    ) WeatherSnapshot {
        const clamped_dt: f32 = clamp(dt, 0.0, 0.12);
        const target: Targets = targetsFor(preset, eye_altitude_m);

        const explicit_change: bool = !self.initialized or preset != self.last_preset or cmd_seq != self.last_cmd_seq;
        if (explicit_change) {
            // Immediate crisp response when the player types `/weather <mode>` (or on world launch)
            // while still allowing smooth multi-frame settling.
            const jump: f32 = if (!self.initialized) 1.0 else 0.90;
            self.rain_amount = lerp(self.rain_amount, target.rain, jump);
            self.snow_amount = lerp(self.snow_amount, target.snow, jump);
            self.overcast_amount = lerp(self.overcast_amount, target.overcast, jump);
            self.mist_boost = lerp(self.mist_boost, target.mist_boost, jump);
            self.wetness = lerp(self.wetness, target.wetness, jump);
            self.snow_frost = lerp(self.snow_frost, target.snow_frost, jump);
            self.wind_base = lerp(self.wind_base, target.wind_base, jump);
            self.leaf_amount = lerp(self.leaf_amount, target.leaf, jump);
            if (preset == .storm) {
                // Cue a dramatic opening thunderbolt ~0.35 s after entering `/weather storm`,
                // framed ~22 deg left of the player's horizontal gaze so it flashes cleanly in view.
                self.lightning_phase_s = 0.0;
                self.lightning_period_s = 4.8;
                const l_len: f32 = sqrt(look_xy[0] * look_xy[0] + look_xy[1] * look_xy[1]);
                const fx: f32 = if (l_len > 1.0e-3) look_xy[0] / l_len else 0.0;
                const fy: f32 = if (l_len > 1.0e-3) look_xy[1] / l_len else 1.0;
                self.lightning_dir = .{
                    fx * 0.927 - fy * 0.375,
                    fy * 0.927 + fx * 0.375,
                };
            } else if (preset == .rain) {
                self.lightning_phase_s = 3.2;
                self.lightning_period_s = 10.5;
            }
            self.last_preset = preset;
            self.last_cmd_seq = cmd_seq;
            self.initialized = true;
        } else {
            const blend: f32 = 1.0 - exp(-clamped_dt * 4.2);
            const surf_blend: f32 = 1.0 - exp(-clamped_dt * 2.4);
            self.rain_amount = lerp(self.rain_amount, target.rain, blend);
            self.snow_amount = lerp(self.snow_amount, target.snow, blend);
            self.overcast_amount = lerp(self.overcast_amount, target.overcast, blend);
            self.mist_boost = lerp(self.mist_boost, target.mist_boost, blend);
            self.wind_base = lerp(self.wind_base, target.wind_base, blend);
            self.leaf_amount = lerp(self.leaf_amount, target.leaf, blend);
            self.wetness = lerp(self.wetness, target.wetness, surf_blend);
            self.snow_frost = lerp(self.snow_frost, target.snow_frost, surf_blend);
        }

        // Gently meandering mountain wind direction + pulsing gust envelope.
        const wind_angle: f32 = 0.62 + 0.34 * sinRad(time_sec * 0.022) + 0.14 * cosRad(time_sec * 0.051);
        const wind_dir: [2]f32 = .{ cosRad(wind_angle), sinRad(wind_angle) };
        const gust_wave: f32 = 0.5 + 0.5 * sinRad(time_sec * 0.42 + 0.7) * sinRad(time_sec * 0.19 + 1.4);
        const wind_strength: f32 = self.wind_base * (0.78 + 0.44 * gust_wave);

        // Monotonic phase integration guarantees foliage never reverses or pops during gusts.
        self.wind_phase += clamped_dt * (1.40 + 2.05 * wind_strength);
        if (self.wind_phase > 6283.1853) {
            self.wind_phase -= 6283.1853;
        }

        // Distant alpine storm cloud lightning active during heavy rainstorms and `/weather storm`.
        var lightning_flash: f32 = 0.0;
        if (self.rain_amount > 0.55) {
            const is_thunder: bool = preset == .storm;
            const period: f32 = if (is_thunder) 4.8 else 11.5;
            self.lightning_phase_s += clamped_dt;
            if (self.lightning_phase_s >= period) {
                self.lightning_phase_s -= period;
                self.lightning_seq +%= 1;
                const az: f32 = 1.25 + 0.95 * sinRad(_f32(self.lightning_seq) * 2.17 + time_sec * 0.11);
                self.lightning_dir = .{ cosRad(az), sinRad(az) };
            }
            const strike_age: f32 = self.lightning_phase_s - 0.32;
            const storm_gain: f32 = if (is_thunder) 1.0 else 0.58;
            lightning_flash = lightningEnvelope(strike_age) * storm_gain * clamp01((self.rain_amount - 0.55) * 2.5);
        } else {
            self.lightning_phase_s = 0.0;
        }

        const foliage_sway_amp_m: f32 = 0.022 + 0.048 * wind_strength;
        const cloud_coverage: f32 = lerp(@as(f32, 0.54), @as(f32, 0.89), self.overcast_amount);
        const mist_multiplier: f32 = 1.0 + self.mist_boost * 1.65;
        const storm_amt: f32 = @max(self.rain_amount, self.snow_amount);
        const god_ray_scale: f32 = clamp(1.0 + self.mist_boost * 0.38 - storm_amt * 0.56, 0.34, 1.42);

        return .{
            .wind_dir = wind_dir,
            .wind_strength = wind_strength,
            .wind_phase = self.wind_phase,
            .foliage_sway_amp_m = foliage_sway_amp_m,
            .rain_amount = self.rain_amount,
            .snow_amount = self.snow_amount,
            .leaf_amount = self.leaf_amount,
            .overcast_amount = self.overcast_amount,
            .mist_multiplier = mist_multiplier,
            .cloud_coverage = cloud_coverage,
            .wetness = self.wetness,
            .snow_frost = self.snow_frost,
            .god_ray_scale = god_ray_scale,
            .lightning_flash = lightning_flash,
            .lightning_dir = self.lightning_dir,
        };
    }
};

/// Return true if `block_type` is living tree foliage or brush (leaves, needles, ferns, reeds, bushes).
/// Leaves block rain/snow in `canopy_z` AND mark columns where drifting forest leaves may spawn, while
/// `solid_roof_z` tracks cabins, terrain, logs, stone, glass, and lake water.
pub fn isFoliageBlock(blocks: *const voxel.BlockRegistry, block_type: u16) bool {
    const b: voxel.BuiltInBlocks = blocks.built_ins;
    return block_type == b.oak_leaves or
        block_type == b.spruce_leaves or
        block_type == b.birch_leaves or
        block_type == b.pine_leaves or
        block_type == b.maple_leaves or
        block_type == b.fern or
        block_type == b.reed or
        block_type == b.berry_bush;
}

/// Scan the 32x32 meter overhead shelter/canopy heightfield centered at `(grid_origin_x, grid_origin_y)`
/// (world meters) into `out_heights` (floating-origin-local meters).
/// Fast-skips uniform-air chunks and caches the last chunk lookup so 1,024 columns run in ~30-50 us.
pub fn sampleShelterGrid(
    world: *const world_sim.ServerWorld,
    floating_origin: [3]i32,
    grid_origin_x: i32,
    grid_origin_y: i32,
    eye_world_z_m: f32,
    out_heights: *[shelter_float_count]f32,
) void {
    const blocks_per_m: i32 = voxel.blocks_per_m;
    const eye_bz: i32 = @floor(eye_world_z_m * _f32(blocks_per_m));
    const top_bz: i32 = eye_bz + 20 * blocks_per_m;
    const bot_bz: i32 = eye_bz - 12 * blocks_per_m;
    const top_chunk_z: i32 = @divFloor(top_bz, voxel.chunk_size);
    const bot_chunk_z: i32 = @divFloor(bot_bz, voxel.chunk_size);
    const origin_z_f: f32 = _f32(floating_origin[2]);
    const inv_bpm: f32 = voxel.block_m;

    var cached_pos: voxel.ChunkPosition = .{ .world_x = 0x7FFF_FFFF, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    var cached_chunk: ?*const voxel.Chunk = null;

    var gy: usize = 0;
    while (gy < shelter_dim) : (gy += 1) {
        const wy_m: i32 = grid_origin_y + _i32(gy);
        const wy_b: i32 = wy_m * blocks_per_m + 1;
        const local_y: u5 = @intCast(@mod(wy_b, voxel.chunk_size));

        var gx: usize = 0;
        while (gx < shelter_dim) : (gx += 1) {
            const wx_m: i32 = grid_origin_x + _i32(gx);
            const wx_b: i32 = wx_m * blocks_per_m + 1;
            const local_x: u5 = @intCast(@mod(wx_b, voxel.chunk_size));

            var solid_z_local: f32 = no_shelter_z_m;
            var canopy_z_local: f32 = no_shelter_z_m;

            var cz: i32 = top_chunk_z;
            chunk_scan: while (cz >= bot_chunk_z) : (cz -= 1) {
                const chunk_base_z: i32 = cz * voxel.chunk_size;
                const pos: voxel.ChunkPosition = .fromWorldPos(
                    .{ wx_b, wy_b, chunk_base_z },
                    .lod_1,
                );
                if (!pos.eqlPos(cached_pos)) {
                    cached_pos = pos;
                    cached_chunk = world.loaded_chunks.get(pos);
                }
                const chunk: *const voxel.Chunk = cached_chunk orelse continue;

                if (chunk.voxels.isUniform()) {
                    const uniform_type: u16 = chunk.getBlock(0, 0, 0).typ;
                    if (uniform_type == 0) {
                        continue;
                    }
                    const hi_bz: i32 = @min(top_bz, chunk_base_z + voxel.chunk_size - 1);
                    const top_local_m: f32 = _f32(hi_bz + 1) * inv_bpm - origin_z_f;
                    if (canopy_z_local == no_shelter_z_m) {
                        canopy_z_local = top_local_m;
                    }
                    if (!isFoliageBlock(world.block_registry, uniform_type)) {
                        solid_z_local = top_local_m;
                        break :chunk_scan;
                    }
                    continue;
                }

                const z_start: i32 = @min(top_bz - chunk_base_z, voxel.chunk_size - 1);
                const z_end: i32 = @max(bot_bz - chunk_base_z, 0);
                var lz_i: i32 = z_start;
                while (lz_i >= z_end) : (lz_i -= 1) {
                    const block_type: u16 = chunk.getBlock(local_x, local_y, @intCast(lz_i)).typ;
                    if (block_type == 0) {
                        continue;
                    }
                    const hit_local_m: f32 = _f32(chunk_base_z + lz_i + 1) * inv_bpm - origin_z_f;
                    if (canopy_z_local == no_shelter_z_m) {
                        canopy_z_local = hit_local_m;
                    }
                    if (!isFoliageBlock(world.block_registry, block_type)) {
                        solid_z_local = hit_local_m;
                        break :chunk_scan;
                    }
                }
            }

            const idx: usize = (gy * shelter_dim + gx) * 2;
            out_heights[idx] = solid_z_local;
            out_heights[idx + 1] = canopy_z_local;
        }
    }
}

/// Pack `floating_origin` modulo `wind_sway.origin_period_m` for seamless GPU foliage sway rebasing.
pub fn packWindOrigin(floating_origin: [3]i32) Vec {
    const p: i32 = wind_sway.origin_period_m;
    return vec4(
        _f32(@mod(floating_origin[0], p)),
        _f32(@mod(floating_origin[1], p)),
        _f32(@mod(floating_origin[2], p)),
        0.0,
    );
}

/// GPU resources and draw helper for Pass 5e2 (compiled only when `cubyz_opts.enable_client == true`).
pub const WeatherRenderer = if (has_client) struct {
    vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    pipeline: z.wgpu.RenderPipelineHandle = .invalid,
    vs_res: z.shader.Resources(weather_vs_io),
    shelter_buf: z.wgpu.BufferHandle = .invalid,
    cpu_shelter: [shelter_float_count]f32,
    state: WeatherState = .{},
    grid_origin_x: i32 = 0x7FFF_FFFF,
    grid_origin_y: i32 = 0x7FFF_FFFF,
    last_floating_origin: [3]i32 = .{ 0, 0, 0 },
    last_shelter_time: f32 = -100.0,
    shelter_valid: bool = false,

    pub fn init(allocator: Allocator, gpu_frame: *z.GpuFrame) Allocator.Error!WeatherRenderer {
        var cpu_shelter: [shelter_float_count]f32 = @splat(no_shelter_z_m);
        const shelter_bytes: u64 = @as(u64, shelter_float_count) * @sizeOf(f32);
        const shelter_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(gpu_frame.device, .{
            .size = shelter_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_weather_shelter",
        });
        errdefer z.wgpu.destroyBuffer(shelter_buf);
        z.wgpu.queueWriteBuffer(gpu_frame.queue, shelter_buf, 0, sliceAsBytes(&cpu_shelter));

        var vs_res: z.shader.Resources(weather_vs_io) = try .init(allocator, gpu_frame, .{
            .initial_ubo = null,
            .shelter = .{ .handle = shelter_buf, .offset = 0, .size = shelter_bytes },
        });
        errdefer vs_res.deinit();

        const label: []const u8 = "cubyz_weather_particles";
        const vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            weather_vs_wgsl,
            label,
        );
        errdefer z.wgpu.destroyShaderModule(vs_mod);
        const fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(
            gpu_frame.device,
            weather_fs_wgsl,
            label,
        );
        errdefer z.wgpu.destroyShaderModule(fs_mod);

        const layouts: [1]z.wgpu.BindGroupLayoutHandle = .{vs_res.bg_layouts[0]};
        const pipeline_layout: z.wgpu.PipelineLayoutHandle = z.wgpu.createPipelineLayout(
            gpu_frame.device,
            &layouts,
            label,
        );
        defer z.wgpu.destroyPipelineLayout(pipeline_layout);

        const state_combo: z.gpu.StateCombo = .fromParts(
            .triangle_list,
            .alpha,
            .less_no_write,
            .none,
            .rgba16_float,
            .depth24_plus,
            1,
        );
        const pipeline_desc: z.gpu.RenderPipelineDescriptor = .{
            .vertex_buffer_layouts = &.{},
            .vs_entry_point = "entry",
            .fs_entry_point = "entry",
            .state = state_combo,
        };
        const encoded_desc: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(allocator, pipeline_desc);
        defer allocator.free(encoded_desc);

        const pipeline: z.wgpu.RenderPipelineHandle = z.wgpu.createRenderPipeline(
            gpu_frame.device,
            pipeline_layout,
            vs_mod,
            fs_mod,
            encoded_desc,
            label,
        );
        errdefer z.wgpu.destroyRenderPipeline(pipeline);

        return .{
            .vs_mod = vs_mod,
            .fs_mod = fs_mod,
            .pipeline = pipeline,
            .vs_res = vs_res,
            .shelter_buf = shelter_buf,
            .cpu_shelter = cpu_shelter,
        };
    }

    pub fn deinit(self: *WeatherRenderer) void {
        if (self.pipeline != .invalid) {
            z.wgpu.destroyRenderPipeline(self.pipeline);
        }
        if (self.fs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.fs_mod);
        }
        if (self.vs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.vs_mod);
        }
        self.vs_res.deinit();
        if (self.shelter_buf != .invalid) {
            z.wgpu.destroyBuffer(self.shelter_buf);
        }
    }

    /// Advance weather state, refresh the 32x32 shelter SSBO when the camera moves or periodically
    /// (picking up newly placed roofs/canopies), and return the frame's shared `WeatherSnapshot`.
    pub fn stepAndSyncShelter(
        self: *WeatherRenderer,
        gpu_frame: *z.GpuFrame,
        world: *const world_sim.ServerWorld,
        floating_origin: [3]i32,
        eye_pos_local: Vec3,
        look_forward: Vec3,
        time_sec: f32,
        dt: f32,
    ) WeatherSnapshot {
        const eye_world_x: f64 = _f64(floating_origin[0]) + _f64(eye_pos_local[0]);
        const eye_world_y: f64 = _f64(floating_origin[1]) + _f64(eye_pos_local[1]);
        const eye_world_z: f32 = @floatCast(_f64(floating_origin[2]) + _f64(eye_pos_local[2]));

        const snap: WeatherSnapshot = self.state.step(
            world.weather_preset,
            world.weather_command_seq,
            time_sec,
            dt,
            eye_world_z,
            .{ look_forward[0], look_forward[1] },
        );

        const half_dim: i32 = @intCast(shelter_dim / 2);
        const target_gx: i32 = floori(i32, _f32(eye_world_x)) - half_dim;
        const target_gy: i32 = floori(i32, _f32(eye_world_y)) - half_dim;
        const origin_changed: bool = floating_origin[0] != self.last_floating_origin[0] or
            floating_origin[1] != self.last_floating_origin[1] or
            floating_origin[2] != self.last_floating_origin[2];
        const moved_cell: bool = target_gx != self.grid_origin_x or target_gy != self.grid_origin_y;
        const periodic_due: bool = (time_sec - self.last_shelter_time) >= 0.45 or time_sec < self.last_shelter_time;

        if (!self.shelter_valid or origin_changed or moved_cell or periodic_due) {
            sampleShelterGrid(world, floating_origin, target_gx, target_gy, eye_world_z, &self.cpu_shelter);
            z.wgpu.queueWriteBuffer(gpu_frame.queue, self.shelter_buf, 0, sliceAsBytes(&self.cpu_shelter));
            self.grid_origin_x = target_gx;
            self.grid_origin_y = target_gy;
            self.last_floating_origin = floating_origin;
            self.last_shelter_time = time_sec;
            self.shelter_valid = true;
        }

        return snap;
    }

    pub const DrawArgs = struct {
        view_proj: Mat,
        eye_pos_local: Vec3,
        cam_right: Vec,
        cam_up: Vec,
        floating_origin: [3]i32,
        active_light_dir: Vec,
        active_light_color: Vec,
        sky_ambient: Vec,
        day_brightness: f32,
        sunset_amount: f32,
        moon_active: bool,
        time_sec: f32,
        resolution_scale: f32,
        quality_density: f32,
        eye_in_water: bool,
        fire_source: Vec,
        snap: WeatherSnapshot,
    };

    /// Upload weather particle UBO and emit ONE GPU-instanced draw call inside Pass 5 (`hdr_pass`).
    pub fn draw(self: *WeatherRenderer, hdr_pass: *z.PassState, args: DrawArgs) void {
        if (args.eye_in_water) {
            return;
        }
        const snap: WeatherSnapshot = args.snap;
        const firefly_possible: bool = args.day_brightness < 0.62 and
            snap.rain_amount < 0.25 and snap.snow_amount < 0.25;
        const active_any: bool = snap.rain_amount > 0.008 or
            snap.snow_amount > 0.008 or
            snap.leaf_amount > 0.008 or
            firefly_possible or
            args.fire_source[3] > 0.05;
        if (!active_any) {
            return;
        }

        const base_budget: f32 = if (args.resolution_scale < 0.70)
            _f32(max_particles_mobile)
        else
            _f32(max_particles_desktop);
        const density_mul: f32 = clamp(args.quality_density, 0.25, 1.0);
        const scaled_budget: f32 = clamp(base_budget * density_mul, 320.0, _f32(max_particles_desktop));
        const instance_count: u32 = @trunc(scaled_budget);

        const grid_min_local_x: f32 = _f32(self.grid_origin_x - args.floating_origin[0]);
        const grid_min_local_y: f32 = _f32(self.grid_origin_y - args.floating_origin[1]);
        const origin_mod_x: f32 = _f32(@mod(args.floating_origin[0], vol_xy_m));
        const origin_mod_y: f32 = _f32(@mod(args.floating_origin[1], vol_xy_m));
        const origin_mod_z: f32 = _f32(@mod(args.floating_origin[2], vol_z_m));

        self.vs_res.writeUbo(.{
            .view_proj = args.view_proj,
            .camera_pos_time = vec4(
                args.eye_pos_local[0],
                args.eye_pos_local[1],
                args.eye_pos_local[2],
                args.time_sec,
            ),
            .cam_right_rain = vec4(
                args.cam_right[0],
                args.cam_right[1],
                args.cam_right[2],
                snap.rain_amount,
            ),
            .cam_up_snow = vec4(
                args.cam_up[0],
                args.cam_up[1],
                args.cam_up[2],
                snap.snow_amount,
            ),
            .wind_leaf = vec4(
                snap.wind_dir[0],
                snap.wind_dir[1],
                snap.wind_strength,
                snap.leaf_amount,
            ),
            .shelter_origin = vec4(grid_min_local_x, grid_min_local_y, _f32(shelter_dim), 1.0),
            .world_origin_counts = vec4(origin_mod_x, origin_mod_y, origin_mod_z, _f32(instance_count)),
            .sun_dir_day = vec4(
                args.active_light_dir[0],
                args.active_light_dir[1],
                args.active_light_dir[2],
                args.day_brightness,
            ),
            .light_color_sunset = vec4(
                args.active_light_color[0],
                args.active_light_color[1],
                args.active_light_color[2],
                args.sunset_amount,
            ),
            .ambient_color_moon = vec4(
                args.sky_ambient[0],
                args.sky_ambient[1],
                args.sky_ambient[2],
                if (args.moon_active) 1.0 else 0.0,
            ),
            .fire_source = args.fire_source,
        });

        z.WgpuBackend.setPipelineHandle(hdr_pass, self.pipeline);
        z.WgpuBackend.invalidateBindGroups(hdr_pass);
        self.vs_res.bind(hdr_pass);
        z.wgpu.render_pass.draw(hdr_pass.pass, .{
            .vertex_count = 6,
            .instance_count = instance_count,
        });
    }
} else struct {};

test "weather_fx: presets converge, storm lightning peaks cleanly, and wind_sway matches flags" {
    var ws: WeatherState = .{};
    const look_n: [2]f32 = .{ 0.0, 1.0 };
    const s0: WeatherSnapshot = ws.step(.clear, 0, 1.0, 0.016, 42.0, look_n);
    try expectApproxEqAbs(@as(f32, 0.0), s0.rain_amount, 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0), s0.snow_amount, 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0), s0.lightning_flash, 1.0e-5);
    try expect(s0.leaf_amount > 0.7);
    try expectApproxEqAbs(@as(f32, 0.54), s0.cloud_coverage, 0.01);

    // Explicit `/weather storm` cues an opening lightning strike and keeps wind phase monotonic.
    var prev_phase: f32 = s0.wind_phase;
    var peak_flash: f32 = 0.0;
    var step_i: usize = 0;
    while (step_i < 45) : (step_i += 1) {
        const t: f32 = 1.0 + _f32(step_i + 1) * 0.016;
        const st: WeatherSnapshot = ws.step(.storm, 1, t, 0.016, 42.0, look_n);
        try expect(st.wind_phase > prev_phase);
        prev_phase = st.wind_phase;
        peak_flash = @max(peak_flash, st.lightning_flash);
    }
    try expect(peak_flash > 0.85);
    var s_rain: WeatherSnapshot = ws.step(.rain, 1, 1.016, 0.016, 42.0, look_n);
    try expect(s_rain.rain_amount > 0.65);
    try expect(s_rain.wind_phase > prev_phase);
    prev_phase = s_rain.wind_phase;

    var i: usize = 0;
    while (i < 90) : (i += 1) {
        s_rain = ws.step(.rain, 1, 1.032 + _f32(i) * 0.033, 0.033, 42.0, look_n);
        try expect(s_rain.wind_phase > prev_phase);
        prev_phase = s_rain.wind_phase;
    }
    try expect(s_rain.rain_amount > 0.98);
    try expect(s_rain.wetness > 0.95);
    try expect(s_rain.cloud_coverage > 0.80);

    // Explicit `/weather snow` swaps rain -> snow, clears wetness, and raises snow_frost.
    var s_snow: WeatherSnapshot = ws.step(.snow, 2, 4.1, 0.033, 42.0, look_n);
    i = 0;
    while (i < 90) : (i += 1) {
        s_snow = ws.step(.snow, 2, 4.133 + _f32(i) * 0.033, 0.033, 42.0, look_n);
    }
    try expect(s_snow.snow_amount > 0.98);
    try expect(s_snow.rain_amount < 0.02);
    try expect(s_snow.snow_frost > 0.95);
    try expect(s_snow.wetness < 0.05);

    // Verify `wind_sway.displace` leaves non-foliage untouched and moves foliage continuously.
    const pos: Vec3 = .{ 3.5, 4.2, 12.0 };
    const origin: Vec = packWindOrigin(.{ 128, -64, 0 });
    const wparams: Vec = vec4(s_rain.wind_dir[0], s_rain.wind_dir[1], s_rain.wind_phase, s_rain.foliage_sway_amp_m);
    const rigid: Vec3 = wind_sway.displace(pos, origin, wparams, 0, 1.0);
    try expectApproxEqAbs(pos[0], rigid[0], 1.0e-6);
    try expectApproxEqAbs(pos[1], rigid[1], 1.0e-6);
    try expectApproxEqAbs(pos[2], rigid[2], 1.0e-6);

    const swayed: Vec3 = wind_sway.displace(pos, origin, wparams, wind_sway.flag_mask, 1.0);
    const moved_sq: f32 = (swayed[0] - pos[0]) * (swayed[0] - pos[0]) +
        (swayed[1] - pos[1]) * (swayed[1] - pos[1]) +
        (swayed[2] - pos[2]) * (swayed[2] - pos[2]);
    try expect(moved_sq > 1.0e-6);
    try expect(moved_sq < 0.04);

    // Origin rebase by an exact multiple of 64 m leaves sway bit-identical.
    const origin_rebased: Vec = packWindOrigin(.{ 128 + 64, -64 - 128, 64 });
    const swayed_rebased: Vec3 = wind_sway.displace(pos, origin_rebased, wparams, wind_sway.flag_mask, 1.0);
    try expectApproxEqAbs(swayed[0], swayed_rebased[0], 1.0e-6);
    try expectApproxEqAbs(swayed[1], swayed_rebased[1], 1.0e-6);
    try expectApproxEqAbs(swayed[2], swayed_rebased[2], 1.0e-6);
}

test "weather_fx: shelter grid separates solid cabin roof from overhead tree canopy" {
    const alloc: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(alloc);
    defer blocks.deinit();
    var items_reg = try @import("items.zig").ItemRegistry.initDefault(alloc, &blocks);
    defer items_reg.deinit();

    var sw: world_sim.ServerWorld = .init(alloc, 42, &blocks, &items_reg);
    defer sw.deinit();

    // Create a single lod0 chunk at (0, 0, 0):
    //   - Cell (2 m, 2 m) -> block (7, 7): solid floor at bz=3, oak_planks cabin roof at bz=15 (5.33 m).
    //   - Cell (4 m, 2 m) -> block (13, 7): solid floor at bz=3 (1.33 m), pine_leaves canopy at bz=18 (6.33 m).
    const chunk_pos: voxel.ChunkPosition = .fromWorldPos(.{ 0, 0, 0 }, .lod_1);
    const chunk: *voxel.Chunk = try alloc.create(voxel.Chunk);
    chunk.* = try voxel.Chunk.init(alloc, chunk_pos);
    try sw.loaded_chunks.put(alloc, chunk_pos, chunk);

    try chunk.setBlock(alloc, 7, 7, 3, .{ .typ = blocks.built_ins.stone, .data = 0 });
    try chunk.setBlock(alloc, 7, 7, 15, .{ .typ = blocks.built_ins.oak_planks, .data = 0 });
    try chunk.setBlock(alloc, 13, 7, 3, .{ .typ = blocks.built_ins.grass, .data = 0 });
    try chunk.setBlock(alloc, 13, 7, 18, .{ .typ = blocks.built_ins.pine_leaves, .data = 0 });

    var grid: [shelter_float_count]f32 = @splat(no_shelter_z_m);
    sampleShelterGrid(&sw, .{ 0, 0, 0 }, 0, 0, 3.0, &grid);

    // Cabin column (gx=2, gy=2): both solid_roof and canopy stop at roof bz=15 -> top at 16/3 m.
    const cabin_idx: usize = (2 * shelter_dim + 2) * 2;
    try expectApproxEqAbs(@as(f32, 16.0 / 3.0), grid[cabin_idx], 0.01);
    try expectApproxEqAbs(@as(f32, 16.0 / 3.0), grid[cabin_idx + 1], 0.01);

    // Forest column (gx=4, gy=2): solid ground at 4/3 m, canopy leaves above at 19/3 m (so drifting leaves spawn!).
    const tree_idx: usize = (2 * shelter_dim + 4) * 2;
    try expectApproxEqAbs(@as(f32, 4.0 / 3.0), grid[tree_idx], 0.01);
    try expectApproxEqAbs(@as(f32, 19.0 / 3.0), grid[tree_idx + 1], 0.01);
    try expect(grid[tree_idx + 1] > grid[tree_idx] + 4.0);

    // Open sky column (gx=6, gy=2): no shelter detected.
    const open_idx: usize = (2 * shelter_dim + 6) * 2;
    try expectApproxEqAbs(no_shelter_z_m, grid[open_idx], 0.01);
    try expectApproxEqAbs(no_shelter_z_m, grid[open_idx + 1], 0.01);
}
