//! examples/cubyz/shaders/weather_particle_vs_io.zig - GPU-instanced alpine weather particle VS schema.
//!
//! Binds ZERO vertex buffers: expands `instance_index` into a camera-wrapped 3D volume of slanted rain
//! streaks, tumbling alpine snowflakes, canopy-spawned drifting leaves, and sunlit forest motes in one
//! draw call, culled against a lightweight 32x32 overhead shelter/canopy heightfield SSBO.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

/// Empty Attributes marks this schema as a vertex-pulled stage with zero vertex buffers.
pub const Attributes = struct {};

/// Group 0, binding 0: camera matrices, wind vector, weather intensities, lighting, and shelter grid bounds.
/// Every field is `Mat` (64 B) or `Vec` (16 B) so Vulkan & WebGPU std140 layout matches Zig byte-for-byte.
pub const Ubo = struct {
    /// Camera view-projection matrix in floating-origin-local meters.
    view_proj: Mat,
    /// xyz = floating-origin-local camera eye position (m), w = elapsed render time (s).
    camera_pos_time: Vec,
    /// xyz = unit camera right vector, w = live rain intensity in [0, 1].
    cam_right_rain: Vec,
    /// xyz = unit camera up vector, w = live snow intensity in [0, 1].
    cam_up_snow: Vec,
    /// xy = unit horizontal wind direction, z = live wind speed scalar (0..1.5), w = clear/breeze leaf & mote factor.
    wind_leaf: Vec,
    /// xy = floating-origin-local minimum (x, y) corner of the 32x32 shelter grid, z = cell count (32), w = inv_cell_m.
    shelter_origin: Vec,
    /// xyz = floating_origin modulo toroidal spans (18, 18, 14) m for pop-free rebasing, w = instance_count (f32).
    world_origin_counts: Vec,
    /// xyz = unit vector toward active light (sun by day, moon by night), w = day_brightness in [0, 1].
    sun_dir_day: Vec,
    /// rgb = active directional light tint (sun or moon), w = sunset_amount in [0, 1].
    light_color_sunset: Vec,
    /// rgb = sky/horizon ambient bounce color, w = 1.0 when moonlit night is active else 0.0.
    ambient_color_moon: Vec,
    /// xyz = nearest active campfire floating-origin-local pos (m), w = fire intensity (0 = none).
    fire_source: Vec,
};

/// Group 0, binding 1: 32x32x2 overhead heightfield in floating-origin-local meters:
/// `[cell * 2 + 0] = solid_roof_z_m` (cabins, caves, terrain, water), `[cell * 2 + 1] = canopy_z_m` (includes leaves).
pub const Storage = struct {
    shelter: shader.StorageBuf(f32, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = struct {
    /// xy = local quad UV in [-1, 1], z = kind (0=rain, 1=snow, 2=leaf, 3=mote, 4=firefly, 5=ember), w = seed.
    uv_kind_seed: Vec,
    /// rgb = lit HDR particle color, a = base opacity modulated by distance/shelter fade.
    color_alpha: Vec,
};
