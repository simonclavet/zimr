//! life_light_vs_io - what `life_light_vs` is given, and what it hands on.
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const cosTurns = zm.cosTurns;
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
    /// How long before the last step the picture is, in seconds. A screen may show more frames than there are steps.
    behind_seconds: f32,
    /// How many kinds share the wheel of colours.
    kinds: f32,
};

pub const Storage = struct {
    /// Where each particle is (x, y), and its kind: `life_kernels.Buffers.bodies`.
    bodies: shader.StorageBuf(Vec, .read),
    /// How each particle came there in the last step: `life_kernels.Buffers.velocity`.
    velocity: shader.StorageBuf(Vec2, .read),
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
    const turn: f32 = kind / kinds + 0.02;
    var color: Vec = .{ 0, 0, 0, 1 };
    inline for (0..3) |channel| {
        const lit: f32 = 0.5 + 0.5 * cosTurns(turn - _f32(channel) / 3.0);
        color[channel] = lit * @sqrt(lit) + 0.05;
    }
    return color;
}
