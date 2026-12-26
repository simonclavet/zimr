//! examples/cubyz/shaders/weather_particle_fs_io.zig - procedural alpine weather particle FS schema.
//!
//! 100% procedural math (zero texture samplers) so rain streaks, 6-fold snowflakes, organic autumn/pine
//! leaves, and sunbeam motes render crisply at any resolution with zero WebGPU sampler-uniformity cost.

const zm = @import("zm");
const Vec = zm.Vec;

pub const Inputs = struct {
    uv_kind_seed: Vec,
    color_alpha: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};
