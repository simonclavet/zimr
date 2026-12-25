//! life_ball_vs_io - what `life_ball_vs` is given, and what it hands on.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const colorWheel = zm.colorWheel;
const shader = @import("shader_interface");
const common = @import("life_ball_common_io.zig");

/// No vertex buffer: everything comes from the kernels' own.
pub const Attributes = struct {};

pub const Ubo = struct {
    /// The place of the room that is in the middle of the picture (x, y, z).
    center: Vec,
    /// The room's size (x, y, z). The fourth is 1, so that one can divide by it.
    room: Vec,
    /// The eye's own directions in the room: to its right, up, and from the middle of the picture back to the eye.
    right: Vec,
    up: Vec,
    toward_eye: Vec,
    /// Where the sun is, as the eye sees it: right, up, and toward the eye.
    sun: Vec,
    /// What a length at a distance of 1 is in the picture's own, where its half width and its half height are both 1.
    zoom: Vec2,
    /// How far the eye is from the middle.
    distance: f32,
    /// How long a pixel is at a distance of 1.
    pixel: f32,
    /// How many kinds share the wheel of colours.
    kinds: f32,
    /// How large a ball is, in reaches.
    radius: f32,
    /// How fast one has to be to be seen at all as more than dust, and to be seen whole.
    slow: f32,
    fast: f32,
    /// How bright the dust is.
    dust: f32,
    /// How bright an engine burns.
    engine: f32,
    /// How many of the shapes are stars. They come first, behind everything.
    stars: u32,
    /// Where in `drawn` the particles begin.
    first_drawn: u32,
};

pub const Storage = struct {
    /// Where each particle is (x, y, z), and its kind: `life_kernels_3d.Buffers.bodies`.
    bodies: shader.StorageBuf(Vec, .read),
    /// How it goes, and how lively it has been.
    velocity: shader.StorageBuf(Vec, .read),
    /// Which way is out of its creature.
    facing: shader.StorageBuf(Vec, .read),
    /// The particles' numbers, the farthest first, from `first_drawn` on.
    drawn: shader.StorageBuf(u32, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;

/// A kind's colour: the kinds lie evenly around the wheel, as in the flat world.
pub fn colorOf(kind: f32, kinds: f32) Vec {
    return colorWheel(kind / kinds + 0.02);
}
