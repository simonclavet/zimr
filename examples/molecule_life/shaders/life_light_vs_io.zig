//! life_light_vs_io - what `life_light_vs` is given, and what it hands on.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const colorWheel = zm.colorWheel;
const shader = @import("shader_interface");
const common = @import("life_light_common_io.zig");

/// No vertex buffer: everything comes from the kernels' own.
pub const Attributes = struct {};

pub const Ubo = struct {
    /// The place of the world that is in the middle of the picture.
    center: Vec2,
    world: Vec2,
    /// From lengths of the world to the picture's own, where its half width and its half height are both 1.
    scale: Vec2,
    /// Half a light's square, in the picture's own lengths.
    half_light: Vec2,
    /// How bright a light is in its middle.
    brightness: f32,
    /// How many kinds share the wheel of colours.
    kinds: f32,
};

pub const Storage = struct {
    /// Where each particle is (x, y), and its kind: `life_kernels.Buffers.bodies`.
    bodies: shader.StorageBuf(Vec, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;

/// The colour of a kind's light: the kinds lie evenly around the wheel.
///
/// It is worked out for every particle, and not looked up in a list of eight. Phones have few places for the numbers
/// a shader is given, and to read one whose place is only known while drawing can cost them more than all the rest.
pub fn colorOf(kind: f32, kinds: f32) Vec {
    return colorWheel(kind / kinds + 0.02);
}
