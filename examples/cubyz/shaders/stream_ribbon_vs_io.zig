//! examples/cubyz/shaders/stream_ribbon_vs_io.zig - vertex shader interface for the lightweight distant
//! waterfall & rapids ribbon (Decision 2 = A: visible across the lake > 55 m, fades smoothly into GPU particles).
const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");
const common = @import("stream_ribbon_common_io.zig");

pub const max_nodes: usize = 17;

pub const Attributes = struct {};

pub const Ubo = struct {
    view_proj: Mat,
    /// Floating-origin-local camera eye (`xyz`) and crossfade opacity `0..1` (`w`).
    eye_fade: Vec,
    /// Active light unit direction (`xyz`) and day brightness (`w`).
    sun_dir_day: Vec,
    /// Active light HDR RGB (`xyz`) and elapsed time in seconds (`w`).
    sun_rgb_time: Vec,
    /// Sky reflection tint (`xyz`) and active segment count (`w`).
    sky_segs: Vec,
    /// Distance fog RGB (`xyz`) and sun haze glow strength (`w`).
    fog_color_glow: Vec,
    /// `(fog_start_m, fog_end_m, mist_density, mist_falloff_inv_m)`.
    fog_params: Vec,
    /// `(eye_rel_z_m, mist_floor_local_z_m, floating_origin_x_m, floating_origin_y_m)`.
    mist_info: Vec,
    /// Centerline node positions in floating-origin-local meters (`xyz`) and cumulative arc length `arc_m` (`w`).
    node_pos_arc: [max_nodes]Vec,
    /// Horizontal right vector (`xy`), half-width in meters (`z`), and foam factor `0..1` (`w`).
    node_right_hw_foam: [max_nodes]Vec,
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = common.Interp;
