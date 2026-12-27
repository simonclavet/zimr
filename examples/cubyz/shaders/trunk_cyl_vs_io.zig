//! examples/cubyz/shaders/trunk_cyl_vs_io.zig - smooth 12-sided cylindrical tree trunk VS schema.
//!
//! Binds ZERO vertex buffers: pulls compact 32-byte (`2 x Vec`) trunk segments from `trunks` SSBO
//! and expands each standing natural tree trunk into a 2-band, 12-sided smooth-shaded bark cylinder
//! with subtle root flare at ground contact and smooth distance shrink-out before the fade horizon.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Attributes = struct {};

/// Group 0, binding 0: camera view-projection, eye position, distance fade band, and origin wrap.
pub const Ubo = struct {
    view_proj: Mat,
    /// xyz = floating-origin-local camera eye position (m), w = elapsed time (s).
    camera_pos_time: Vec,
    /// x = fade_start_m, y = fade_end_m, z = blocks_per_m (3.0), w = unused.
    fade_params: Vec,
    /// xyz = floating_origin modulo 64 m (for deterministic organic lean invariant to rebasing), w = unused.
    origin_mod: Vec,
};

/// Group 0, binding 1: packed `2 x Vec` per trunk instance:
///   `[i * 2 + 0]` = `(local_x, local_y, local_z_bot, shaft_radius_m)`
///   `[i * 2 + 1]` = `(flare_extra_m, height_m, bark_tex_layer_f, sky_light)`
/// After the trunks, the bands of the trail flags tied to them (`trunk_shape.packBand`).
pub const Storage = struct {
    trunks: shader.StorageBuf(Vec, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = struct {
    /// xy = cylindrical bark UV (seam-free integer wraps around circumference), z = block_atlas layer, w = root AO.
    /// On a flag's band: its linear red and green, and in z its blue, below zero: -1 - blue.
    uv_layer_ao: Vec,
    /// xyz = floating-origin-local world position (m), w = sky_light in [0, 1].
    world_pos_sky: Vec,
    /// xyz = smooth outward cylindrical normal, w = local height above trunk base (m).
    normal_height: Vec,
};
