//! examples/cubyz/shaders/hiker_capsule_vs_io.zig - zero-VBO instanced smooth 3D capsule VS schema.
//!
//! Renders local hiker silhouette segments (`hiker.OutlineSegment`) from one compact SSBO where each
//! capsule instance occupies 2 `Vec`s: `(from_x, from_y, from_z, radius_m)` and `(to_x, to_y, to_z, 0)`.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Attributes = struct {};

pub const Ubo = struct {
    view_proj: Mat,
};

pub const Storage = struct {
    capsules: shader.StorageBuf(Vec, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = struct {};
