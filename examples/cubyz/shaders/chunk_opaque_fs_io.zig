//! examples/cubyz/shaders/chunk_opaque_fs_io.zig - opaque voxel chunk fragment shader schema.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

/// Four packed Vec4 varyings matching `chunk_opaque_vs_io.Outputs`.
pub const Inputs = struct {
    uv_layer_tint: Vec,
    world_pos_ao: Vec,
    normal_sky: Vec,
    block_light_anim: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};

/// Group 1: procedural block texture array, directional sun/moon shadow map, and the picture of the blocks around the
/// nearest fire.
pub const Samplers = struct {
    block_atlas: shader.Sampler2DArray(.albedo, .{}),
    sun_shadow: shader.Sampler2D(.albedo, .{}),
    fire_occ: shader.Sampler2D(.albedo, .{}),
};

/// Group 2, binding 0: lighting, sun/moon shadows, 8 clustered dynamic firelights, and fog parameters.
/// Every field is `Vec` (16 B) or `Mat` (64 B) so Vulkan & WebGPU std140 layout matches Zig byte-for-byte.
pub const Ubo = struct {
    /// xyz = unit vector toward sun, w = strength of the moon's glow in the fog.
    sun_dir: Vec,
    /// rgb = sunlight tint, w = unused.
    sun_color: Vec,
    /// rgb = indirect hemisphere sky ambient, w = unused.
    sky_ambient: Vec,
    /// rgb = atmospheric horizon fog color, w = strength of the sun's glow in it.
    fog_color: Vec,
    /// xyz = floating-origin-relative camera position, w = unused.
    camera_pos: Vec,
    /// xyz = unit vector the camera looks along, w = the size of a pixel one metre in front of it, in metres.
    view_axis: Vec,
    /// x = fog_start, y = fog_end, z = day_brightness (0.15..1.0), w = time_sec.
    params: Vec,
    /// 8 dynamic campfire/match point lights: xyz = floating-origin-local pos, w = radius_m (0 = off).
    fire_pos_rad: [8]Vec,
    /// 8 dynamic campfire/match colors: rgb = warm fire radiance color, w = flickering intensity.
    fire_col_int: [8]Vec,
    /// xyz = floating-origin-local lowest corner of the box of blocks around fire 0, w = its shadows are on (0 or 1).
    shadow_meta: Vec,
    /// x = sun_shadow_enabled (0/1), y = texel_size (1/1024), z = base_bias, w = moon_active (0/1).
    sun_shadow_params: Vec,
    /// Texel-snapped orthographic light-space view-projection matrix (floating-origin-local -> NDC).
    sun_light_vp: Mat,
    /// xy = where the floating origin lies in the world, in meters, less whole turns of `growth_tone.turn_m`.
    origin_in_turn: Vec,
    /// x = active_water_local_z (m), y = shore wetness active weight [0, 1], zw = unused.
    water_wet_shore: Vec,
    /// xyz = active waterfall plunge floating-origin-local pos (m), w = wet spray radius (m, 0 = off).
    waterfall_wet_spray: Vec,
};
