//! examples/cubyz/shaders/trunk_cyl_fs_io.zig - smooth cylindrical bark fragment shader schema.
//!
//! Shares `block_atlas` (real procedural oak/spruce/birch/pine/deadwood bark) and `sun_shadow` (PCF
//! directional shadows) with `chunk_opaque_fs`, plus full Wave 1 outdoor GI/valley mist, 8 clustered
//! campfires, Wave 2 rain wetness sheen & snow frost, and linear distance output in `hdr_scene_rt.a`.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Inputs = struct {
    uv_layer_ao: Vec,
    world_pos_sky: Vec,
    normal_height: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};

/// Group 1: shared procedural block texture array (bark layers) + directional sun/moon shadow map.
pub const Samplers = struct {
    block_atlas: shader.Sampler2DArray(.albedo, .{}),
    sun_shadow: shader.Sampler2D(.albedo, .{}),
};

/// Group 2, binding 0: full outdoor lighting, shadows, 8 campfires, valley mist, wetness & snow frost.
pub const Ubo = struct {
    sun_dir: Vec,
    sun_color: Vec,
    sky_ambient: Vec,
    fog_color: Vec,
    camera_pos: Vec,
    params: Vec,
    fire_pos_rad: [8]Vec,
    fire_col_int: [8]Vec,
    sun_shadow_params: Vec,
    sun_light_vp: Mat,
    /// xy = origin_in_turn, z = rain wetness [0, 1], w = snow frost [0, 1].
    origin_weather: Vec,
};
