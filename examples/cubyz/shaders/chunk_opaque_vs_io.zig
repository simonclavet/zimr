//! examples/cubyz/shaders/chunk_opaque_vs_io.zig - vertex-pulled opaque chunk VS schema.
//!
//! Binds ZERO vertex buffers: pulls 8-byte `FaceData` pairs from `faces` (`StorageBuf(u32, .read)`)
//! indexed by `vertex_index / 6`, and each chunk's lowest corner and voxel size, in blocks, from
//! `chunks` (`StorageBuf(Vec, .read)`) indexed by `instance_index` (`block_size.placeInMeters`).

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

/// Empty Attributes marks this schema as a vertex stage with zero vertex buffers.
pub const Attributes = struct {};

/// Group 0, binding 0: camera view-projection matrix (floating-origin-relative Z-up).
pub const Ubo = struct {
    view_proj: Mat,
    camera_pos: Vec,
    /// xyz = unit vector the camera looks along, w = the size of a pixel one metre in front of it, in metres; 0 there
    /// leaves the faces their own size.
    view_axis: Vec,
    /// xy = unit horizontal wind direction, z = continuous wind wave phase, w = foliage sway amplitude in meters.
    wind_params: Vec,
    /// xyz = floating_origin modulo `wind_sway.origin_period_m` (meters) so origin rebasing never pops foliage phase.
    wind_origin: Vec,
};

/// Group 0, bindings 1 and 2: packed 2 x u32 FaceData arena + the chunks' table.
pub const Storage = struct {
    faces: shader.StorageBuf(u32, .read),
    chunks: shader.StorageBuf(Vec, .read),
};

/// Builtin vertex and instance indices driving vertex pulling and chunk slot selection.
pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

/// Four packed Vec4 varyings matching `chunk_opaque_fs_io.Inputs`.
pub const Outputs = struct {
    /// xy = block face UV, 1 from voxel to voxel, z = texture array layer index (f32), w = FaceTintKind (0..3).
    uv_layer_tint: Vec,
    /// xyz = floating-origin-relative world position, w = interpolated corner AO in [0.42, 1.0].
    world_pos_ao: Vec,
    /// xyz = unit outward face normal, w = sky light in [0, 1].
    normal_sky: Vec,
    /// xyz = RGB block/torch light in [0, 1], w = `FaceAppearance.anim_flags` of `meshing.zig`.
    block_light_anim: Vec,
};
