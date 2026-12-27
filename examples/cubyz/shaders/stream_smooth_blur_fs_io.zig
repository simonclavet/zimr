//! examples/cubyz/shaders/stream_smooth_blur_fs_io.zig - separable narrow-range fluid depth blur FS schema.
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
    /// xy = 1-texel step direction `(du, dv)`, z = narrow-range depth threshold (m), w = sigma_r (m).
    params: Vec,
};
