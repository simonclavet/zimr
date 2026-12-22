//! examples/cubyz/shaders/chunk_opaque_fs_io.zig - opaque voxel chunk fragment shader schema.

const zm = @import("zm");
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

/// Group 1, bindings 0 (texture_2d_array) and 1 (sampler).
pub const Samplers = struct {
    block_atlas: shader.Sampler2DArray(.albedo, .{}),
};

/// Group 2, binding 0: lighting, sun direction, and atmospheric distance fog parameters.
pub const Ubo = struct {
    /// xyz = unit vector toward sun, w = unused.
    sun_dir: Vec,
    /// rgb = sunlight tint, w = unused.
    sun_color: Vec,
    /// rgb = indirect hemisphere sky ambient, w = unused.
    sky_ambient: Vec,
    /// rgb = atmospheric horizon fog color, w = unused.
    fog_color: Vec,
    /// xyz = floating-origin-relative camera position, w = unused.
    camera_pos: Vec,
    /// x = fog_start, y = fog_end, z = day_brightness (0.15..1.0), w = time_sec.
    params: Vec,
};
