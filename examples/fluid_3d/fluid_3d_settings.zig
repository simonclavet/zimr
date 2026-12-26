//! fluid_3d_settings - scenarios, viscoelastic materials, moving-box voxel river canyon generation, and initial
//! particle/raft placement for `fluid_3d`.
const std = @import("std");
const Random = std.Random;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const cbrt = zm.cbrt;
const clamp = zm.clamp;
const hash32 = zm.hash32;
const length3 = zm.length3;
const pi = zm.pi;
const splat = zm.splat;
const trunci = zm.trunci;
pub const fk = @import("fluid_3d_kernels.zig");

/// Available 3D fluid scenarios: fixed glass tank classics + moving-box voxel river rapids with a buoyant raft.
pub const Scenario = enum {
    dam_break,
    double_wave,
    water_drop,
    river_rapids,
    zero_g_orb,

    pub fn label(scenario: Scenario) [:0]const u8 {
        return switch (scenario) {
            .dam_break => "dam break",
            .double_wave => "double wave",
            .water_drop => "water drop",
            .river_rapids => "river rapids",
            .zero_g_orb => "zero-g orb",
        };
    }

    pub fn next(scenario: Scenario) Scenario {
        return switch (scenario) {
            .dam_break => .double_wave,
            .double_wave => .water_drop,
            .water_drop => .river_rapids,
            .river_rapids => .zero_g_orb,
            .zero_g_orb => .dam_break,
        };
    }
};

/// Material presets showcasing Clavet (2005) double density relaxation + linear/quadratic viscosity.
pub const Material = enum {
    water,
    honey,
    mercury,
    luminous,

    pub fn label(material: Material) [:0]const u8 {
        return switch (material) {
            .water => "water",
            .honey => "honey",
            .mercury => "mercury",
            .luminous => "luminous",
        };
    }
};

/// Physical parameters of the 3D Clavet fluid. Defaults give lively, coarse, 60 fps phone-ready water.
pub const Physics = struct {
    /// Active particle count (8,192 phone default, 16,384 desktop default; scales cleanly up to 65,532).
    count: u32 = 16_384,
    /// Simulation speed multiplier on the 120 Hz fixed clock.
    speed: f32 = 1.0,
    /// Gravity magnitude in reaches / step^2 (at 120 steps/s, 0.0028 gives crisp, weighty splashes).
    gravity: f32 = 0.0028,
    /// Use full 3D phone accelerometer gravity (enabled automatically on phones only).
    phone_gravity: bool = false,
    /// Fit the rectangular glass prism to the phone's screen aspect ratio and lock straight-on view (phones only).
    phone_prism: bool = false,
    /// Target 3D quadratic rest density (~4.2 matches ~42 neighbours inside a unit sphere).
    rest_density: f32 = 4.2,
    /// Compression/cohesion pressure stiffness `k`.
    far_stiffness: f32 = 0.0062,
    /// Short-range anti-clumping near-pressure stiffness `k_near`.
    near_stiffness: f32 = 0.015,
    /// Clavet Algorithm 5 linear viscosity `sigma` (honey, oil, thick syrup).
    linear_viscosity: f32 = 0.008,
    /// Clavet Algorithm 5 quadratic viscosity `beta` (shock damping, suppresses interpenetration).
    quad_viscosity: f32 = 0.085,
    /// Surface cohesion multiplier when `rho < rest_density` (1.0 = water, >1.4 = mercury droplets).
    cohesion: f32 = 1.0,
    /// Fraction of normal velocity absorbed on wall impact.
    wall_stop: f32 = 0.65,
    /// Tangential wall/riverbed friction.
    wall_friction: f32 = 0.06,
    /// Continuous sinusoidal gravity rock to drive waves in closed tank scenarios.
    wave_maker: bool = false,
    /// 3D whirlpool swirl around the vertical tank center.
    vortex: bool = false,
    /// Include the 2-way GPU-coupled floating wooden raft (always enabled in river rapids, optional in tank).
    has_raft: bool = false,
    /// Downstream flow speed in moving-box river rapids mode (reaches / step).
    river_flow: f32 = 0.135,
};

/// Visual look and rendering settings.
pub const Look = struct {
    /// Droplet visual radius in reaches (generous for coarse 4k-16k particles so water reads as one body).
    droplet_size: f32 = 0.36,
    /// Overall exposure on `LightCanvas`.
    brightness: f32 = 1.18,
    /// HDR bloom share (`LightCanvas.Look.glow`).
    glow: f32 = 0.14,
    /// Motion trail half-life in seconds (`LightCanvas.Look.trail`).
    trail: f32 = 0.0,
    /// Translucent optical density (0.25 = crystal clear glass water, 0.85 = dense opaque liquid).
    opacity: f32 = 0.56,
    /// Deep interior RGB color (linear).
    deep_color: Vec = .{ 0.010, 0.105, 0.34, 1.0 },
    /// Shallow/crest RGB color (linear).
    shallow_color: Vec = .{ 0.055, 0.58, 0.78, 1.0 },
    /// Whitewater foam RGB color (linear).
    foam_color: Vec = .{ 0.95, 0.98, 1.0, 1.0 },
    /// Specular gloss boost (higher for mercury/water, softer for honey).
    specular: f32 = 1.25,
    /// Additive luminous energy share (for glowing plasma/energy fluid look).
    luminous: f32 = 0.0,
    /// Slow automatic camera orbit rate (turns per minute; 0 = manual only).
    turning: f32 = 0.0,
};

/// Full configuration of a `fluid_3d` run.
pub const Settings = struct {
    scenario: Scenario = .dam_break,
    material: Material = .water,
    physics: Physics = .{},
    look: Look = .{},
    /// Phone viewport aspect ratio (`width / height`) used when `usesPhonePrism()` is active; `0` on desktop.
    phone_aspect: f32 = 0.0,

    /// Apply a material preset's viscosity, cohesion, and optical appearance, keeping count and scenario.
    pub fn applyMaterial(settings: *Settings, material: Material) void {
        settings.material = material;
        switch (material) {
            .water => {
                settings.physics.linear_viscosity = 0.008;
                settings.physics.quad_viscosity = 0.085;
                settings.physics.cohesion = 1.0;
                settings.physics.wall_friction = 0.06;
                settings.look.deep_color = .{ 0.010, 0.105, 0.34, 1.0 };
                settings.look.shallow_color = .{ 0.055, 0.58, 0.78, 1.0 };
                settings.look.foam_color = .{ 0.95, 0.98, 1.0, 1.0 };
                settings.look.opacity = 0.56;
                settings.look.specular = 1.25;
                settings.look.luminous = 0.0;
                settings.look.glow = 0.14;
                settings.look.trail = 0.0;
                settings.look.brightness = 1.18;
            },
            .honey => {
                settings.physics.linear_viscosity = 0.30;
                settings.physics.quad_viscosity = 0.12;
                settings.physics.cohesion = 1.25;
                settings.physics.wall_friction = 0.22;
                settings.look.deep_color = .{ 0.38, 0.11, 0.008, 1.0 };
                settings.look.shallow_color = .{ 0.98, 0.58, 0.04, 1.0 };
                settings.look.foam_color = .{ 1.0, 0.86, 0.42, 1.0 };
                settings.look.opacity = 0.76;
                settings.look.specular = 1.05;
                settings.look.luminous = 0.0;
                settings.look.glow = 0.12;
                settings.look.trail = 0.0;
                settings.look.brightness = 1.18;
            },
            .mercury => {
                settings.physics.linear_viscosity = 0.005;
                settings.physics.quad_viscosity = 0.06;
                settings.physics.cohesion = 1.75;
                settings.physics.wall_friction = 0.01;
                settings.look.deep_color = .{ 0.025, 0.032, 0.048, 1.0 };
                settings.look.shallow_color = .{ 0.26, 0.32, 0.42, 1.0 };
                settings.look.foam_color = .{ 0.88, 0.94, 1.0, 1.0 };
                settings.look.opacity = 0.94;
                settings.look.specular = 3.2;
                settings.look.luminous = 0.0;
                settings.look.glow = 0.20;
                settings.look.trail = 0.0;
                settings.look.brightness = 1.18;
            },
            .luminous => {
                settings.physics.linear_viscosity = 0.006;
                settings.physics.quad_viscosity = 0.07;
                settings.physics.cohesion = 0.95;
                settings.physics.wall_friction = 0.03;
                settings.look.deep_color = .{ 0.06, 0.12, 0.95, 1.0 };
                settings.look.shallow_color = .{ 0.04, 0.98, 0.82, 1.0 };
                settings.look.foam_color = .{ 0.92, 0.98, 1.0, 1.0 };
                settings.look.opacity = 0.24;
                settings.look.specular = 0.9;
                settings.look.luminous = 0.52;
                settings.look.glow = 0.36;
                settings.look.trail = 0.035;
                settings.look.brightness = 1.05;
            },
        }
    }

    /// Simulation box size in reaches. Scales smoothly with `cbrt(count)` in tank scenarios so 4k to 65k particles
    /// keep identical physical rest density and dramatic fill proportions; fits a volume-preserving rectangular prism
    /// to the phone screen when `usesPhonePrism()` is active; uses exact voxel-aligned dimensions in river rapids mode.
    pub fn boxSize(settings: *const Settings) Vec {
        if (settings.scenario == .river_rapids) {
            const voxel_size: f32 = settings.voxelSize();
            return .{
                _f32(fk.voxel_dims.columns) * voxel_size,
                _f32(fk.voxel_dims.rows) * voxel_size,
                _f32(fk.voxel_dims.layers) * voxel_size,
                1,
            };
        }
        const count_ratio: f32 = _f32(settings.physics.count) / 16_384.0;
        if (settings.usesPhonePrism()) {
            const base_volume: f32 = 22.0 * 15.0 * 15.0 * count_ratio;
            const aspect: f32 = clamp(settings.phone_aspect, 0.42, 2.40);
            const depth_ratio: f32 = 0.56;
            const face_mean: f32 = cbrt(base_volume / depth_ratio);
            const sqrt_aspect: f32 = @sqrt(aspect);
            return .{ face_mean * sqrt_aspect, face_mean / sqrt_aspect, face_mean * depth_ratio, 1 };
        }
        const scale: f32 = cbrt(count_ratio);
        return .{ 22.0 * scale, 15.0 * scale, 15.0 * scale, 1 };
    }

    /// World size of one voxel in `k.voxel_field`, scaled gently with particle count in river mode.
    pub fn voxelSize(settings: *const Settings) f32 {
        const scale: f32 = cbrt(_f32(settings.physics.count) / 16_384.0);
        return clamp(0.74 * scale, 0.50, 1.15);
    }

    /// Whether the active scenario uses the 3D voxel SDF canyon.
    pub fn usesVoxels(settings: *const Settings) bool {
        return settings.scenario == .river_rapids;
    }

    /// Whether the active scenario includes the 2-way GPU raft.
    pub fn usesRaft(settings: *const Settings) bool {
        return settings.scenario == .river_rapids or settings.physics.has_raft;
    }

    /// Whether the closed glass tank reshapes into a screen-fit rectangular prism (phone-only tank scenarios).
    pub fn usesPhonePrism(settings: *const Settings) bool {
        return settings.physics.phone_prism and
            settings.phone_aspect > 0.0 and
            settings.scenario != .river_rapids and
            settings.scenario != .zero_g_orb;
    }
};

// ---- Procedural 3D Voxel River Canyon (infinite along +X, matching Outfirst Trails river scale) ----

/// Winding river centerline Z coordinate at world X.
pub fn riverCenterZ(world_x: f32, box_z: f32) f32 {
    return box_z * 0.5 + 1.5 * @sin(world_x * 0.075) + 0.6 * @sin(world_x * 0.032);
}

/// Stepped downhill riverbed elevation at world X (gentle slope plus crisp 1.2 m waterfall ledges every 15 reaches).
pub fn riverBedY(world_x: f32) f32 {
    const gentle_slope: f32 = -0.095 * world_x;
    const ledge_period: f32 = 15.0;
    const ledge_index: f32 = @floor(world_x / ledge_period);
    const phase: f32 = (world_x / ledge_period) - ledge_index;
    // Steep drop over the first 12% of each period, flat rapid run over the rest.
    const smooth_step: f32 = clamp(phase / 0.12, 0.0, 1.0);
    return gentle_slope - (ledge_index + smooth_step) * 1.25;
}

/// Half-width of the carved river channel at world X (6.2 to 7.4 reaches wide so water runs ~3 reaches deep).
pub fn riverHalfWidth(world_x: f32) f32 {
    return 6.6 + 0.9 * @sin(world_x * 0.055 + 0.7);
}

/// Deterministic staggered boulder test at world `(wx, wy, wz)`. Boulders protrude cleanly above the rapids surface.
fn isRiverBoulder(
    wx: f32,
    wy: f32,
    wz: f32,
    bed_y: f32,
    center_z: f32,
    half_w: f32,
) bool {
    const seg_len: f32 = 8.5;
    const seg_i: i32 = @floor(wx / seg_len);
    const seg_u: u32 = @bitCast(seg_i);
    // Keep the spawn chute clear right under the raft at start.
    if (seg_i == 1) {
        return false;
    }
    const h0: u32 = hash32(seg_u *% 2654435761 +% 17);
    const h1: u32 = hash32(seg_u *% 2246822519 +% 91);
    const h2: u32 = hash32(seg_u *% 3266489917 +% 43);
    if ((h0 & 15) >= 12) {
        return false;
    }
    const side: f32 = if ((seg_u & 1) == 0) 1.0 else -1.0;
    const bx: f32 = (_f32(seg_i) + 0.25 + 0.5 * (_f32(h0 >> 8) / _f32(1 << 24))) * seg_len;
    const bz: f32 = center_z + side * half_w * (0.28 + 0.34 * (_f32(h1 >> 8) / _f32(1 << 24)));
    const radius: f32 = 1.35 + 0.75 * (_f32(h2 >> 8) / _f32(1 << 24));
    const by: f32 = bed_y + radius * 1.15;
    const dx: f32 = wx - bx;
    const dy: f32 = (wy - by) * 0.85;
    const dz: f32 = wz - bz;
    return (dx * dx + dy * dy + dz * dz) < radius * radius;
}

/// True when the voxel centered at world `(wx, wy, wz)` is solid canyon rock or river boulder.
pub fn isRiverVoxelSolid(
    wx: f32,
    wy: f32,
    wz: f32,
    box_z: f32,
) bool {
    const center_z: f32 = riverCenterZ(wx, box_z);
    const half_w: f32 = riverHalfWidth(wx);
    const bed_y: f32 = riverBedY(wx);
    const bank_dist: f32 = @max(@abs(wz - center_z) - half_w, 0.0);
    // Flat channel bed + steep rocky canyon walls rising cleanly above the ~3-reach-deep river.
    const wall_rise: f32 = bank_dist * 1.45 + 0.28 * bank_dist * bank_dist;
    const ground_y: f32 = bed_y + wall_rise;
    if (wy <= ground_y) {
        return true;
    }
    return isRiverBoulder(wx, wy, wz, bed_y, center_z, half_w);
}

/// Optimal sliding-box origin for a given downstream river travel `travel_x` (snapped to `voxel_size` so the voxel
/// grid never shimmers as the box advances downriver).
pub fn riverOriginFor(travel_x: f32, box_x: f32, voxel_size: f32) Vec {
    const snapped_x: f32 = @floor(travel_x / voxel_size) * voxel_size;
    // Keep the downstream floor near y = origin.y + 1.8 so the waterfall inlet sits comfortably inside the box height.
    const low_bed: f32 = riverBedY(snapped_x + box_x * 0.85);
    const snapped_y: f32 = @floor((low_bed - 2.0) / voxel_size) * voxel_size;
    return .{ snapped_x, snapped_y, 0.0, 0.0 };
}

/// Fill a `fk.voxel_dims` solid occupancy grid for `[origin, origin + dims * voxel_size]` and bake the packed 8-bit
/// 3D signed distance field into `out_packed` (`fk.voxel_words` words). Zero heap allocation.
pub fn bakeRiverVoxels(
    origin: Vec,
    voxel_size: f32,
    box_z: f32,
    out_solid: []bool,
    scratch_out: []f32,
    scratch_in: []f32,
    out_packed: []u32,
) void {
    const dims: k.voxel_field.Dims = fk.voxel_dims;
    for (0..dims.layers) |z| {
        const wz: f32 = origin[2] + (_f32(z) + 0.5) * voxel_size;
        for (0..dims.rows) |y| {
            const wy: f32 = origin[1] + (_f32(y) + 0.5) * voxel_size;
            for (0..dims.columns) |x| {
                const wx: f32 = origin[0] + (_f32(x) + 0.5) * voxel_size;
                const idx: usize = (z * dims.rows + y) * dims.columns + x;
                out_solid[idx] = isRiverVoxelSolid(wx, wy, wz, box_z);
            }
        }
    }
    k.voxel_field.bakeFromSolids(out_solid, dims, fk.voxel_max_dist, scratch_out, scratch_in, out_packed);
}

/// Fill initial particle positions and velocities for `settings.scenario` at equilibrium spacing (~0.464 reaches).
pub fn spawnParticles(
    settings: *const Settings,
    origin: Vec,
    out_positions: []Vec,
    out_velocities: []Vec,
) void {
    const count: usize = settings.physics.count;
    const box: Vec = settings.boxSize();
    const spacing: f32 = 0.464;
    const wall_pad: f32 = @min(0.45, box[2] * 0.05);
    var dice: Random.DefaultPrng = .init(0x3df1a1d);
    const random: Random = dice.random();

    switch (settings.scenario) {
        .dam_break => {
            const block_x: f32 = box[0] * 0.46;
            const block_z: f32 = box[2] - 2.0 * wall_pad;
            const nx: usize = @max(1, trunci(usize, block_x / spacing));
            const nz: usize = @max(1, trunci(usize, block_z / spacing));
            for (0..count) |i| {
                const ix: usize = i % nx;
                const iz: usize = (i / nx) % nz;
                const iy: usize = i / (nx * nz);
                const jx: f32 = (random.float(f32) - 0.5) * 0.14;
                const jy: f32 = (random.float(f32) - 0.5) * 0.14;
                const jz: f32 = (random.float(f32) - 0.5) * 0.14;
                const px: f32 = clamp(wall_pad + (_f32(ix) + 0.5) * spacing + jx, 0.25, box[0] - 0.25);
                const py: f32 = clamp(wall_pad + (_f32(iy) + 0.5) * spacing + jy, 0.25, box[1] - 0.25);
                const pz: f32 = clamp(wall_pad + (_f32(iz) + 0.5) * spacing + jz, 0.25, box[2] - 0.25);
                out_positions[i] = .{ origin[0] + px, origin[1] + py, origin[2] + pz, 0.0 };
                out_velocities[i] = splat(0);
            }
        },
        .double_wave => {
            const half: usize = count / 2;
            const block_x: f32 = box[0] * 0.28;
            const block_z: f32 = box[2] - 2.0 * wall_pad;
            const nx: usize = @max(1, trunci(usize, block_x / spacing));
            const nz: usize = @max(1, trunci(usize, block_z / spacing));
            for (0..count) |i| {
                const is_right: bool = i >= half;
                const local_i: usize = if (is_right) i - half else i;
                const ix: usize = local_i % nx;
                const iz: usize = (local_i / nx) % nz;
                const iy: usize = local_i / (nx * nz);
                const jx: f32 = (random.float(f32) - 0.5) * 0.14;
                const jy: f32 = (random.float(f32) - 0.5) * 0.14;
                const jz: f32 = (random.float(f32) - 0.5) * 0.14;
                const offset_x: f32 = wall_pad + (_f32(ix) + 0.5) * spacing + jx;
                const px: f32 = if (is_right) box[0] - offset_x else offset_x;
                const py: f32 = clamp(wall_pad + (_f32(iy) + 0.5) * spacing + jy, 0.25, box[1] - 0.25);
                const pz: f32 = clamp(wall_pad + (_f32(iz) + 0.5) * spacing + jz, 0.25, box[2] - 0.25);
                out_positions[i] = .{
                    origin[0] + clamp(px, 0.25, box[0] - 0.25),
                    origin[1] + py,
                    origin[2] + pz,
                    0.0,
                };
                out_velocities[i] = .{ if (is_right) -0.05 else 0.05, 0, 0, 0 };
            }
        },
        .water_drop => {
            // 65% calm pool across the floor + 35% giant sphere suspended high above the center.
            const pool_count: usize = (count * 65) / 100;
            const nx: usize = @max(1, trunci(usize, (box[0] - 2.0 * wall_pad) / spacing));
            const nz: usize = @max(1, trunci(usize, (box[2] - 2.0 * wall_pad) / spacing));
            for (0..pool_count) |i| {
                const ix: usize = i % nx;
                const iz: usize = (i / nx) % nz;
                const iy: usize = i / (nx * nz);
                const jx: f32 = (random.float(f32) - 0.5) * 0.14;
                const jy: f32 = (random.float(f32) - 0.5) * 0.12;
                const jz: f32 = (random.float(f32) - 0.5) * 0.14;
                const px: f32 = clamp(wall_pad + (_f32(ix) + 0.5) * spacing + jx, 0.25, box[0] - 0.25);
                const py: f32 = clamp(wall_pad + (_f32(iy) + 0.5) * spacing + jy, 0.25, box[1] - 0.25);
                const pz: f32 = clamp(wall_pad + (_f32(iz) + 0.5) * spacing + jz, 0.25, box[2] - 0.25);
                out_positions[i] = .{ origin[0] + px, origin[1] + py, origin[2] + pz, 0.0 };
                out_velocities[i] = splat(0);
            }
            const drop_count: usize = count - pool_count;
            const drop_vol: f32 = _f32(drop_count) * spacing * spacing * spacing;
            const min_side: f32 = @min(box[0], @min(box[1], box[2]));
            const drop_r: f32 = @min(cbrt(drop_vol / (4.0 / 3.0 * pi)), @min(box[1] * 0.28, min_side * 0.36));
            const drop_center: Vec = .{ box[0] * 0.5, box[1] - drop_r - 0.85, box[2] * 0.5, 0 };
            const side_n: i32 = @max(1, trunci(i32, @ceil((2.0 * drop_r) / spacing)));
            var placed: usize = pool_count;
            var iz_s: i32 = -side_n;
            while (iz_s <= side_n and placed < count) : (iz_s += 1) {
                var iy_s: i32 = -side_n;
                while (iy_s <= side_n and placed < count) : (iy_s += 1) {
                    var ix_s: i32 = -side_n;
                    while (ix_s <= side_n and placed < count) : (ix_s += 1) {
                        const ox: f32 = _f32(ix_s) * spacing;
                        const oy: f32 = _f32(iy_s) * spacing;
                        const oz: f32 = _f32(iz_s) * spacing;
                        if (ox * ox + oy * oy + oz * oz <= drop_r * drop_r) {
                            const jx: f32 = (random.float(f32) - 0.5) * 0.08;
                            const jy: f32 = (random.float(f32) - 0.5) * 0.08;
                            const jz: f32 = (random.float(f32) - 0.5) * 0.08;
                            const p: Vec = drop_center + Vec{ ox + jx, oy + jy, oz + jz, 0 };
                            out_positions[placed] = .{ origin[0] + p[0], origin[1] + p[1], origin[2] + p[2], 0.08 };
                            out_velocities[placed] = .{ 0, -0.07, 0, 0 };
                            placed += 1;
                        }
                    }
                }
            }
            while (placed < count) : (placed += 1) {
                const jx: f32 = (random.float(f32) - 0.5) * drop_r * 0.6;
                const jy: f32 = (random.float(f32) - 0.5) * drop_r * 0.6;
                const jz: f32 = (random.float(f32) - 0.5) * drop_r * 0.6;
                const p: Vec = drop_center + Vec{ jx, jy, jz, 0 };
                out_positions[placed] = .{ origin[0] + p[0], origin[1] + p[1], origin[2] + p[2], 0.08 };
                out_velocities[placed] = .{ 0, -0.07, 0, 0 };
            }
        },
        .river_rapids => {
            // Fill the carved river channel on a jittered equilibrium lattice above the sloped bed.
            const nx: usize = @max(1, trunci(usize, (box[0] - 1.6) / spacing));
            const nz_max: usize = @max(1, trunci(usize, (box[2] - 2.4) / spacing));
            var placed: usize = 0;
            var iy: usize = 0;
            while (placed < count and iy < 24) : (iy += 1) {
                const layer_h: f32 = 0.65 + _f32(iy) * spacing;
                var ix: usize = 0;
                while (placed < count and ix < nx) : (ix += 1) {
                    const wx: f32 = origin[0] + 0.8 + (_f32(ix) + 0.5) * spacing;
                    const cz: f32 = riverCenterZ(wx, box[2]);
                    const hw: f32 = riverHalfWidth(wx) * 0.84;
                    const bed_y: f32 = riverBedY(wx);
                    var iz: usize = 0;
                    while (placed < count and iz < nz_max) : (iz += 1) {
                        const wz: f32 = origin[2] + 1.2 + (_f32(iz) + 0.5) * spacing;
                        if (@abs(wz - cz) > hw) {
                            continue;
                        }
                        const jx: f32 = (random.float(f32) - 0.5) * 0.09;
                        const jy: f32 = (random.float(f32) - 0.5) * 0.07;
                        const jz: f32 = (random.float(f32) - 0.5) * 0.09;
                        const wy: f32 = clamp(bed_y + layer_h + jy, origin[1] + 0.4, origin[1] + box[1] - 0.6);
                        out_positions[placed] = .{
                            clamp(wx + jx, origin[0] + 0.3, origin[0] + box[0] - 0.3),
                            wy,
                            clamp(wz + jz, origin[2] + 0.4, origin[2] + box[2] - 0.4),
                            0.08,
                        };
                        out_velocities[placed] = .{ settings.physics.river_flow * 0.85, -0.01, 0, 0 };
                        placed += 1;
                    }
                }
            }
            while (placed < count) : (placed += 1) {
                const ux: f32 = random.float(f32);
                const uz: f32 = random.float(f32) * 2.0 - 1.0;
                const wx: f32 = origin[0] + 0.8 + ux * (box[0] - 1.6);
                const cz: f32 = riverCenterZ(wx, box[2]);
                const hw: f32 = riverHalfWidth(wx) * 0.78;
                const wy: f32 = clamp(riverBedY(wx) + 2.2, origin[1] + 0.4, origin[1] + box[1] - 0.6);
                out_positions[placed] = .{
                    wx,
                    wy,
                    clamp(cz + uz * hw, origin[2] + 0.6, origin[2] + box[2] - 0.6),
                    0.12,
                };
                out_velocities[placed] = .{ settings.physics.river_flow * 0.85, -0.01, 0, 0 };
            }
        },
        .zero_g_orb => {
            // Equilibrium lattice sphere so the weightless liquid orb holds together cleanly under cohesion!
            const vol: f32 = _f32(count) * spacing * spacing * spacing;
            const radius: f32 = @min(cbrt(vol / (4.0 / 3.0 * pi)) * 1.03, box[1] * 0.42);
            const center: Vec = .{ box[0] * 0.5, box[1] * 0.5, box[2] * 0.5, 0 };
            const side_n: i32 = @max(1, trunci(i32, @ceil((2.0 * radius) / spacing)));
            var placed: usize = 0;
            var iz_s: i32 = -side_n;
            while (iz_s <= side_n and placed < count) : (iz_s += 1) {
                var iy_s: i32 = -side_n;
                while (iy_s <= side_n and placed < count) : (iy_s += 1) {
                    var ix_s: i32 = -side_n;
                    while (ix_s <= side_n and placed < count) : (ix_s += 1) {
                        const ox: f32 = _f32(ix_s) * spacing;
                        const oy: f32 = _f32(iy_s) * spacing;
                        const oz: f32 = _f32(iz_s) * spacing;
                        if (ox * ox + oy * oy + oz * oz <= radius * radius) {
                            const jx: f32 = (random.float(f32) - 0.5) * 0.08;
                            const jy: f32 = (random.float(f32) - 0.5) * 0.08;
                            const jz: f32 = (random.float(f32) - 0.5) * 0.08;
                            const off: Vec = .{ ox + jx, oy + jy, oz + jz, 0 };
                            const p: Vec = center + off;
                            const spin: Vec = .{ -off[2] * 0.010, off[0] * 0.004, off[0] * 0.010, 0 };
                            out_positions[placed] = .{ origin[0] + p[0], origin[1] + p[1], origin[2] + p[2], 0.0 };
                            out_velocities[placed] = spin;
                            placed += 1;
                        }
                    }
                }
            }
            while (placed < count) : (placed += 1) {
                const rx: f32 = (random.float(f32) - 0.5) * radius * 0.7;
                const ry: f32 = (random.float(f32) - 0.5) * radius * 0.7;
                const rz: f32 = (random.float(f32) - 0.5) * radius * 0.7;
                const p: Vec = center + Vec{ rx, ry, rz, 0 };
                out_positions[placed] = .{ origin[0] + p[0], origin[1] + p[1], origin[2] + p[2], 0.0 };
                out_velocities[placed] = splat(0);
            }
        },
    }
}

/// Initial 4-`Vec` rigid-body state of the GPU floating raft (uploaded to `position[fk.raft_slot .. +4]`).
pub fn initialRaftState(settings: *const Settings, origin: Vec) [4]Vec {
    const box: Vec = settings.boxSize();
    if (settings.scenario == .river_rapids) {
        const rx: f32 = origin[0] + box[0] * 0.44;
        const rz: f32 = riverCenterZ(rx, box[2]);
        const ry: f32 = riverBedY(rx) + 3.6;
        return .{
            .{ rx, ry, rz, 0.25 },
            .{ settings.physics.river_flow * 0.85, 0, 0, settings.physics.river_flow * 0.85 },
            .{ 0, 0, 0, 1 },
            .{ 0, 0, 0, 0 },
        };
    }
    return .{
        .{ origin[0] + box[0] * 0.62, origin[1] + box[1] * 0.42, origin[2] + box[2] * 0.5, 0.0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 1 },
        .{ 0, 0, 0, 0 },
    };
}

/// True for phone-sized viewports (portrait or short landscape screens), false for desktop windows.
pub fn isPhoneViewport(width: f32, height: f32) bool {
    return @min(width, height) < 560.0 or height > width;
}

/// Choose a smooth 60 fps starting particle count for the viewport size: 8,192 coarse particles on phones, 16,384 on
/// desktop screens.
pub fn usualCount(width: f32, height: f32) u32 {
    return if (isPhoneViewport(width, height)) 8_192 else 16_384;
}

/// Build `fk.Params` for a substep from settings, current grid layout, sliding box origin, and interaction state.
pub fn buildParams(
    settings: *const Settings,
    layout: k.room_grid.Layout,
    origin: Vec,
    gravity_vec: Vec,
    pointer_pos: Vec,
    pointer_force: f32,
    paddle_forward: f32,
    paddle_turn: f32,
    camera_center: Vec,
    camera_look: Vec,
    step_index: u32,
) fk.Params {
    const box: Vec = settings.boxSize();
    const half_diag: f32 = length3(box) * 0.55;
    const is_river: bool = settings.scenario == .river_rapids;
    const inlet_x: f32 = origin[0] + 1.8;
    const inlet_bed_y: f32 = if (is_river) riverBedY(inlet_x) - origin[1] else 0.0;
    const inlet_half_z: f32 = if (is_river) riverHalfWidth(inlet_x) * 0.55 else box[2] * 0.35;
    return .{
        .count = settings.physics.count,
        .columns = layout.columns,
        .rows = layout.rows,
        .layers = layout.layers,
        .origin_x = origin[0],
        .origin_y = origin[1],
        .origin_z = origin[2],
        .step_index = step_index,
        .box_x = box[0],
        .box_y = box[1],
        .box_z = box[2],
        .voxel_size = settings.voxelSize(),
        .cell_x = layout.cell_size[0],
        .cell_y = layout.cell_size[1],
        .cell_z = layout.cell_size[2],
        .rest_density = settings.physics.rest_density,
        .far_stiffness = settings.physics.far_stiffness,
        .near_stiffness = settings.physics.near_stiffness,
        .linear_viscosity = settings.physics.linear_viscosity,
        .quad_viscosity = settings.physics.quad_viscosity,
        .gravity_x = gravity_vec[0],
        .gravity_y = gravity_vec[1],
        .gravity_z = gravity_vec[2],
        .cohesion = settings.physics.cohesion,
        .wall_stop = settings.physics.wall_stop,
        .wall_friction = settings.physics.wall_friction,
        .vortex_strength = if (settings.physics.vortex) 0.0042 else 0.0,
        .river_flow = settings.physics.river_flow,
        .pointer_x = pointer_pos[0],
        .pointer_y = pointer_pos[1],
        .pointer_z = pointer_pos[2],
        .pointer_force = pointer_force,
        .has_voxels = if (settings.usesVoxels()) 1 else 0,
        .has_raft = if (settings.usesRaft()) 1 else 0,
        .river_mode = if (is_river) 1 else 0,
        .inlet_bed_y = inlet_bed_y,
        .paddle_forward = paddle_forward,
        .paddle_turn = paddle_turn,
        .center_x = camera_center[0],
        .center_y = camera_center[1],
        .center_z = camera_center[2],
        .look_x = camera_look[0],
        .look_y = camera_look[1],
        .look_z = camera_look[2],
        .depth_far = half_diag,
        .depth_near = -half_diag,
        .inlet_half_z = inlet_half_z,
    };
}
