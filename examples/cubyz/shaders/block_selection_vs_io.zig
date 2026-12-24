//! examples/cubyz/shaders/block_selection_vs_io.zig - zero-VBO highlight box VS schema.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Attributes = struct {};

pub const Ubo = struct {
    view_proj: Mat,
    /// xyz = the box's lowest corner, in metres from the floating origin.
    box_low: Vec,
    /// xyz = how long it is along each axis, in metres.
    box_size: Vec,
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = struct {
    uv: Vec2,
};
