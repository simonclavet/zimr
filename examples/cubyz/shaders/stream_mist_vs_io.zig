//! examples/cubyz/shaders/stream_mist_vs_io.zig - vertex shader interface for 48-quad waterfall plunge mist.
const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");
const common = @import("stream_mist_common_io.zig");

pub const Attributes = struct {};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;

pub const Ubo = struct {
    view_proj: Mat,
    /// xyz = waterfall plunge floating-origin-local pos (m), w = horizontal pool spread radius (m).
    plunge_rad: Vec,
    /// xyz = camera eye floating-origin-local pos (m), w = global fade [0, 1].
    eye_fade: Vec,
    /// xyz = camera right unit vector, w = elapsed time (s).
    cam_right_time: Vec,
    /// xyz = camera up unit vector, w = max rise height (m).
    cam_up_rise: Vec,
    /// xy = wind unit dir, z = wind_strength [0, 1], w = downstream drift bias.
    wind_info: Vec,
    /// xy = horizontal downstream flow unit dir, zw = unused.
    flow_dir: Vec,
    /// xyz = active light (sun/moon) unit dir, w = day_brightness.
    sun_dir_day: Vec,
    /// rgb = active light linear HDR tint, w = sunset_amount [0, 1].
    sun_color_sunset: Vec,
    /// rgb = sky hemisphere ambient linear HDR, w = overcast [0, 1].
    sky_overcast: Vec,
    /// rgb = horizon fog color, w = sun/moon Mie haze strength.
    fog_color_glow: Vec,
    /// x = fog_start, y = fog_end, z = mist_density, w = mist_falloff.
    fog_params: Vec,
    /// x = eye_above_mist, y = mist_base_local_z, zw = floating_origin xy.
    mist_info: Vec,
    /// xyz = nearest campfire local pos, w = radius (m, 0 = off).
    fire_pos_rad: Vec,
    /// rgb = nearest campfire HDR color, w = flickering intensity.
    fire_col_int: Vec,
};
