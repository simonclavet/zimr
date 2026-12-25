//! examples/cubyz/shaders/entity_bounced_fs_io.zig - the schema of the things' fragment shader with the light that
//! bounces: all that `entity_box_fs_io.zig` has, which cannot be imported here (a file belongs to one module), and at
//! the end what leads to the points of light, as in `chunk_bounced_fs_io.zig`. `BouncedPicture.settingsOf` in
//! `renderer.zig` puts the settings together.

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
    /// The shadows of what is no part of the land (`thing_shadow.zig`).
    thing_shadow: shader.Sampler2D(.albedo, .{}),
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
    /// The way from a place here to the light's, which counts in blocks from a place of its own: times the blocks in a
    /// meter, and then xyz. w = the finest level of points.
    light_offset: Vec,
    /// xyz = the eye that the points lie around, for the light. w = how many levels of them there are.
    light_eye: Vec,
    /// rgb = the light on a face turned right at the sun, or at the moon by night; as light, no brightness. w = how
    /// bright the fires burn just now, beside their mean.
    straight_light: Vec,
    /// x = how much of all this is shown: it fades in when a world begins. y = 1 where something throws a shadow into
    /// `thing_shadow`, else 0. z and w are free.
    light_shown: Vec,
};

/// Bound after the settings, in their group.
pub const Storage = struct {
    /// The points of light (`src/gpu/forest_light_points.zig`).
    points: shader.StorageBuf(u32, .read),
};
