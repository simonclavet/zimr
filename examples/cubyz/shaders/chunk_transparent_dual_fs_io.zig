//! examples/cubyz/shaders/chunk_transparent_dual_fs_io.zig - dual-source transparent voxel FS schema.
//!
//! Declares both `out_color` (`@blend_src(0)`) and `blend_src_1` (`@blend_src(1)`), enabling
//! physically motivated Beer-Lambert multiplicative absorption + Fresnel reflection + dynamic
//! campfire water reflections + zero-copy 2D toroidal SWE lake ripples & foam in a single pass.

const zm = @import("zm");
const Vec = zm.Vec;
const shader = @import("shader_interface");

/// Matches `chunk_opaque_vs_io.Outputs` so transparent chunks reuse the exact same vertex shader.
pub const Inputs = struct {
    uv_layer_tint: Vec,
    world_pos_ao: Vec,
    normal_sky: Vec,
    block_light_anim: Vec,
};

/// `spv_vulkan` and `spv2wgsl` promote `out_color` to Index 0 and `blend_src_1` to Index 1.
pub const Outputs = struct {
    out_color: Vec,
    blend_src_1: Vec,
};

pub const Samplers = struct {
    block_atlas: shader.Sampler2DArray(.albedo, .{}),
};

/// Zero-copy read of the local 128x128 toroidal 2D shallow-water ripple + foam grid (`Group 2, Binding 1`).
pub const Storage = struct {
    /// Packed `Vec{ dh_dx, dh_dy, depth_m, foam }` written by `water_surface_kernels.advectFoam`.
    water_surface: shader.StorageBuf(Vec, .read),
};

pub const Ubo = struct {
    sun_dir: Vec,
    sun_color: Vec,
    sky_ambient: Vec,
    fog_color: Vec,
    camera_pos: Vec,
    /// xyz = unit vector the camera looks along, w = the size of a pixel one metre in front of it, in metres.
    view_axis: Vec,
    /// x = fog_start, y = fog_end, z = day_brightness, w = time_sec.
    params: Vec,
    /// x = camera_underwater (0 or 1), y = sunset_amount, z = wetness (chop + raindrop rings), w = overcast.
    water_state: Vec,
    /// x = grid_origin_local_x, y = grid_origin_local_y, z = wrap_x (0..127), w = wrap_y (0..127).
    water_grid: Vec,
    /// x = active_water_local_z, y = swe_strength (0..1), z = wind_dir_x, w = wind_dir_y.
    water_env: Vec,
    /// x = wind_strength, y = rain_amount, z = camera_underwater, w = unused.
    water_weather: Vec,
    /// 8 dynamic campfire/match point lights: xyz = floating-origin-local pos, w = radius_m (0 = off).
    fire_pos_rad: [8]Vec,
    /// 8 dynamic campfire/match colors: rgb = warm fire radiance color, w = flickering intensity.
    fire_col_int: [8]Vec,
};
