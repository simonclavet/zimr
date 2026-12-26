//! examples/cubyz/shaders/chunk_transparent_dual_fs_io.zig - dual-source transparent voxel FS schema.
//!
//! Declares both `out_color` (`@blend_src(0)`) and `blend_src_1` (`@blend_src(1)`), enabling
//! physically motivated Beer-Lambert multiplicative absorption + Fresnel reflection + dynamic
//! campfire water reflections in a single pass (`src0 * 1 + dst * src1`).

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
    /// 8 dynamic campfire/match point lights: xyz = floating-origin-local pos, w = radius_m (0 = off).
    fire_pos_rad: [8]Vec,
    /// 8 dynamic campfire/match colors: rgb = warm fire radiance color, w = flickering intensity.
    fire_col_int: [8]Vec,
};
