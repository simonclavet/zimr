//! examples/cubyz/shaders/sky_dome_vs_io.zig - zero-VBO fullscreen 3D sky ray vertex schema.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Attributes = struct {};

pub const Ubo = struct {
    /// xyz = unit camera forward vector (Z-up), w = tan(fovy / 2).
    cam_forward_tan: Vec,
    /// xyz = unit camera right vector, w = aspect ratio (width / height).
    cam_right_aspect: Vec,
    /// xyz = unit camera up vector, w = 0.
    cam_up: Vec,
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
};

pub const Outputs = struct {
    /// xyz = unnormalized world-space view ray direction (Z-up), w = 0.
    ray_dir: Vec,
    /// Screen-space UV `(0..1, y-down)` for blue-noise 3D volumetric cloud raymarch dithering.
    v_uv: Vec2,
};
