//! examples/cubyz/shaders/hdr_bloom_bright_fs_io.zig - HDR soft-knee bright-pass extraction FS schema.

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
    /// x = threshold (e.g. 1.02), y = knee (e.g. 0.25), z = unused, w = unused.
    params: Vec,
};
