//! examples/cubyz/shaders/entity_box_fs_io.zig - 3D entity/item/particle/held-item fragment schema.

const zm = @import("zm");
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
};
