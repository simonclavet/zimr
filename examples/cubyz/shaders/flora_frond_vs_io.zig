//! examples/cubyz/shaders/flora_frond_vs_io.zig - 3D wind-swaying meadow grass, wildflowers & canopy fronds VS.
//!
//! Binds ZERO vertex buffers and needs ZERO fragment `discard`: expands each 32-byte (`2 x Vec`) flora
//! instance into `36` vertices (`12` opaque crisp triangles) of arched 3D grass blades, alpine wildflower
//! stems + blossoms, drooping pine/spruce needle boughs, or broadleaf oak/birch/maple canopy clusters.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");

pub const Attributes = struct {};

/// Group 0, binding 0: camera view-projection, wind wave state, and distance fade horizons.
pub const Ubo = struct {
    view_proj: Mat,
    /// xyz = floating-origin-local camera eye position (m), w = elapsed render time (s).
    camera_pos_time: Vec,
    /// xy = unit horizontal wind direction, z = continuous wind wave phase, w = foliage sway amplitude (m).
    wind_params: Vec,
    /// xyz = floating_origin modulo 64 m (seamless wind phase across origin rebasing), w = unused.
    wind_origin: Vec,
    /// x = grass_fade_start_m, y = grass_fade_end_m, z = frond_fade_start_m, w = frond_fade_end_m.
    fade_params: Vec,
};

/// Group 0, binding 1: packed `2 x Vec` per flora clump instance:
///   `[i * 2 + 0]` = `(local_x, local_y, local_z, scale_m)`
///   `[i * 2 + 1]` = `(species_f, yaw_rad, sky_light, seed_01)`
///   species: 0=meadow_grass, 1=wildflower, 2=pine_bough, 3=spruce_bough, 4=oak, 5=birch, 6=maple, 7=berry_bush
pub const Storage = struct {
    flora: shader.StorageBuf(Vec, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = struct {
    /// rgb = linear base species albedo (before growth_tone); w = signed AO (`+ao` applies growth_tone, `-ao` skips).
    albedo_ao: Vec,
    /// xyz = floating-origin-local world position (m), w = sky_light in [0, 1].
    world_pos_sky: Vec,
    /// xyz = unit outward shading normal, w = tip height fraction in [0, 1] (for snow frost & backlight).
    normal_tip: Vec,
};
