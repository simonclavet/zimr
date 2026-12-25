//! examples/cubyz/shaders/hiker_outline_fs_io.zig - dark-ink + thin-light-rim silhouette contour FS schema.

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
    /// Two-channel silhouette mask (`R` = terrain-visible hiker, `G` = whole union hiker body).
    mask: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// `x = 1 / width`, `y = 1 / height`, `z = outline_alpha (0..1)`, `w = stroke_px (logical pt * DPR)`.
    texel_params: Vec,
    /// `rgb` = dark ink contour color, `a` = peak dark ink opacity.
    ink_color: Vec,
    /// `rgb` = thin light exterior rim color, `a` = peak light rim opacity.
    rim_color: Vec,
};
