//! examples/cubyz/shaders/stream_smooth_comp_fs_io.zig - Desktop Rich SSFR HDR liquid composite FS schema.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Inputs = struct {
    v_uv: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Samplers = struct {
    smooth_depth: shader.Sampler2D(.albedo, .{}),
    fluid_thick: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// x = inv_width, y = inv_height, z = tan_half_fov, w = aspect.
    proj_texel: Vec,
    /// xyz = eye floating-origin-local pos (m), w = global fluid alpha [0, 1].
    eye_alpha: Vec,
    /// xyz = camera right unit vector, w = elapsed time (s).
    cam_right_time: Vec,
    /// xyz = camera up unit vector, w = sunset_amount [0, 1].
    cam_up_sunset: Vec,
    /// xyz = camera forward unit vector, w = overcast [0, 1].
    cam_fwd_overcast: Vec,
    /// xyz = active light (sun/moon) unit dir, w = day_brightness.
    sun_dir_day: Vec,
    /// rgb = active light linear HDR tint, w = specular scale.
    sun_color_spec: Vec,
    /// rgb = sky hemisphere ambient linear HDR, w = moon_active (0 or 1).
    sky_moon: Vec,
    /// rgb = horizon fog color, w = sun/moon Mie haze glow strength.
    fog_color_glow: Vec,
    /// x = fog_start, y = fog_end, z = mist_density, w = mist_falloff.
    fog_params: Vec,
    /// x = eye_above_mist, y = mist_base_local_z, zw = floating_origin xy.
    mist_info: Vec,
};
