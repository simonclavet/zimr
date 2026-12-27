//! examples/cubyz/shaders/stream_smooth_splat_vs_io.zig - vertex shader interface for Desktop Rich SSFR splats.
const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");
const common = @import("stream_smooth_splat_common_io.zig");

pub const Attributes = struct {};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;

pub const Storage = struct {
    bodies: shader.StorageBuf(Vec, .read),
    velocity: shader.StorageBuf(Vec, .read),
    ahead: shader.StorageBuf(Vec, .read),
    density: shader.StorageBuf(Vec, .read),
    places: shader.StorageBuf(u32, .read),
};

pub const Ubo = struct {
    view_proj: Mat,
    /// xyz = eye floating-origin-local pos (m), w = base droplet radius (m).
    eye_radius: Vec,
    /// xyz = camera right unit vector, w = fluid rest density.
    cam_right_rest: Vec,
    /// xyz = camera up unit vector, w = global particle fade [0, 1].
    cam_up_opacity: Vec,
    /// xyz = camera forward unit vector, w = pixel scale at 1 m.
    cam_fwd_pixel: Vec,
    /// xyz = anchor_m - floating_origin (m), w = unused.
    anchor_offset: Vec,
    /// xyz = nearest campfire local pos, w = radius (m, 0 = off).
    fire_pos_rad: Vec,
    /// rgb = nearest campfire HDR color, w = flickering intensity.
    fire_col_int: Vec,
    first_drawn: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};
