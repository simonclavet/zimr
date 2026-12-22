//! examples/cubyz/shaders/block_selection_vs_io.zig - zero-VBO targeted block highlight VS schema.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Attributes = struct {};

pub const Ubo = struct {
    view_proj: Mat,
    /// xyz = floating-origin-relative target block min corner, w = inflation margin (e.g. 0.005).
    box_origin_pad: Vec,
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = struct {
    uv: Vec2,
};
