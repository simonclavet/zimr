//! life_light_vs_io - what `life_light_vs` is given, and what it hands on.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");
const common = @import("life_light_common_io.zig");

/// No vertex buffer: everything comes from the kernels' own.
pub const Attributes = struct {};

/// As many as `life_rules.most_kinds`.
pub const most_colors: u32 = 8;

pub const Ubo = struct {
    /// The place of the world that is in the middle of the picture.
    center: Vec2,
    world: Vec2,
    /// From lengths of the world to the picture's own, where its half width and its half height are both 1.
    scale: Vec2,
    /// Half a light's square, in the picture's own lengths.
    half_light: Vec2,
    /// How long before the last step the picture is, in seconds. A screen may show more frames than there are steps.
    behind_seconds: f32,
    /// One for each kind.
    colors: [most_colors]Vec,
};

pub const Storage = struct {
    /// Where each particle is (x, y), its kind, and its speed: `life_kernels.Buffers.bodies`.
    bodies: shader.StorageBuf(Vec, .read),
    /// How each particle came there in the last step: `life_kernels.Buffers.velocity`.
    velocity: shader.StorageBuf(Vec2, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;
