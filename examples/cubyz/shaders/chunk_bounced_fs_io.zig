//! examples/cubyz/shaders/chunk_bounced_fs_io.zig - the schema of the land's fragment shader with the light that
//! bounces: all that `chunk_opaque_fs_io.zig` has, which cannot be imported here (a file belongs to one module), and at
//! the end what leads to the points of light. `BouncedPicture.settingsOf` in `renderer.zig` puts the settings together.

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
    /// The shadows of what is no part of the land (`thing_shadow.zig`).
    thing_shadow: shader.Sampler2D(.albedo, .{}),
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
