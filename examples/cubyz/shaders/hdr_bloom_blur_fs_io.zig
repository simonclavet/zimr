//! examples/cubyz/shaders/hdr_bloom_blur_fs_io.zig - 9-tap separable Gaussian blur FS schema.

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
    src: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// xy = step vector in UV space (`(texel_x, 0)` for H pass, `(0, texel_y)` for V pass).
    dir: Vec,
};
