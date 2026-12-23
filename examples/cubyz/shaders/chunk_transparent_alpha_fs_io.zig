//! examples/cubyz/shaders/chunk_transparent_alpha_fs_io.zig - single-source alpha fallback FS schema.
//!
//! Identical uniform/sampler layout to `chunk_transparent_dual_fs_io.zig`, used automatically on
//! WebGPU/Vulkan devices that do not advertise `dual-source-blending`.

const zm = @import("zm");
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Inputs = struct {
    uv_layer_tint: Vec,
    world_pos_ao: Vec,
    normal_sky: Vec,
    block_light_anim: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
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
    params: Vec,
    water_state: Vec,
    fire_pos_rad: [8]Vec,
    fire_col_int: [8]Vec,
};
