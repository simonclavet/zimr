//! examples/cubyz/shaders/entity_box_vs_io.zig - zero-VBO instanced 3D oriented box VS schema.
//!
//! Renders world mobs, spinning dropped items, voxel break particles, 3D wooden signs, and
//! first-person held tools/blocks (inside the `0.0..0.001` depth viewport) from one flat SSBO
//! where each instance occupies 3 `Vec`s (`pos+yaw`, `half_extents+pitch`, `rgb+tex_layer`).

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Attributes = struct {};

pub const Ubo = struct {
    view_proj: Mat,
    camera_pos: Vec,
};

pub const Storage = struct {
    boxes: shader.StorageBuf(Vec, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = struct {
    /// xy = face UV in [0, 1], z = texture array layer (< 0 means solid untextured albedo), w = 0.
    uv_layer: Vec,
    /// xyz = world/view position, w = how much one sees through the box, from 0 to 1.
    world_pos: Vec,
    /// xyz = rotated outward unit normal, w = unused.
    normal: Vec,
    /// rgb = tint / solid albedo color, w = emissive glow boost (0..1).
    tint_emissive: Vec,
};
