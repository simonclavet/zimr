//! examples/cubyz/shaders/entity_box_fs_io.zig - 3D entity/item/particle/held-item fragment schema.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Inputs = struct {
    uv_layer: Vec,
    world_pos: Vec,
    normal: Vec,
    /// rgb = albedo tint, w = HDR emissive boost (0 = standard lit, 1.5..4.5 = blooming ember/flame).
    tint_emissive: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Samplers = struct {
    block_atlas: shader.Sampler2DArray(.albedo, .{}),
    sun_shadow: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    sun_dir: Vec,
    sun_color: Vec,
    sky_ambient: Vec,
    fog_color: Vec,
    camera_pos: Vec,
    /// x = fog_start, y = fog_end, z = day_brightness, w = fog_enable (1 world, 0 held-item).
    params: Vec,
    /// 8 dynamic campfire/match point lights: xyz = local pos, w = radius_m (0 = off).
    fire_pos_rad: [8]Vec,
    /// 8 dynamic campfire/match colors: rgb = warm flame color, w = flickering intensity.
    fire_col_int: [8]Vec,
    /// x = the light of the sky around the eye, from 0 to 1, as the land has it; y = how much of the sun reaches the
    /// hand, whose place is in no shadow map.
    daylight: Vec,
    /// As in `chunk_opaque_fs_io.zig`: x = the shadow map is on (0 or 1), y = the size of its texel, z = bias, w = the
    /// moon casts it (0 or 1).
    sun_shadow_params: Vec,
    /// From where a box lies to its place in the shadow map.
    sun_light_vp: Mat,
};
