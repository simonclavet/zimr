//! examples/cubyz/shaders/sun_shadow_vs_io.zig - directional sun/moon shadow-map vertex schema.
//!
//! Reuses the exact `faces` (`StorageBuf(u32, .read)`) and `chunks` (`StorageBuf(Vec, .read)`)
//! arenas from `chunk_opaque_vs_io.zig` so the shadow pass draws voxel geometry with zero VBOs.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Attributes = struct {};

/// Group 0, binding 0: texel-snapped orthographic light-space view-projection matrix.
pub const Ubo = struct {
    light_vp: Mat,
    /// xy = unit horizontal wind direction, z = continuous wind wave phase, w = foliage sway amplitude in meters.
    wind_params: Vec,
    /// xyz = floating_origin modulo `wind_sway.origin_period_m` (meters) matching `chunk_opaque_vs_io.Ubo`.
    wind_origin: Vec,
};

/// Group 0, bindings 1 and 2: shared opaque face arena + per-chunk floating-origin descriptor table.
pub const Storage = struct {
    faces: shader.StorageBuf(u32, .read),
    chunks: shader.StorageBuf(Vec, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = struct {
    /// x = linear orthographic light-space depth in [0, 1], yzw = unused.
    light_depth: Vec,
};
