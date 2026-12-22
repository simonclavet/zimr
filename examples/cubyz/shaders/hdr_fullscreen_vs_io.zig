//! examples/cubyz/shaders/hdr_fullscreen_vs_io.zig - zero-VBO fullscreen post-process VS schema.

const zm = @import("zm");
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Attributes = struct {};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = struct {
    v_uv: Vec2,
};
