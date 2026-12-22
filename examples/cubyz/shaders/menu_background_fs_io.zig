//! examples/cubyz/shaders/menu_background_fs_io.zig - IO schema for Cubyz's animated voxel panorama background.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Inputs = struct {
    frag_tex_coord: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Ubo = struct {
    resolution: Vec2,
    time_sec: f32,
    /// Normalized day cycle in [0, 1] (0.25 = morning, 0.5 = noon, 0.78 = sunset, 0.0 = night).
    day_phase: f32,
    /// Subtle darken factor (0.0 on title screen, 0.45 behind modal menus).
    dim_amount: f32,
    /// Horizontal camera pan offset driven slightly by mouse parallax.
    parallax_x: f32,
    parallax_y: f32,
    _pad0: f32 = 0.0,
};
